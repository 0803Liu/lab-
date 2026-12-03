import json
import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, FunctionCall
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.types import (
    ChatAssistantMessage,
    ChatSystemMessage,
    ChatToolResultMessage,
    ChatUserMessage,
    text_content_block_from_string as text,
)

from lr6_config import (
    API_KEY,
    BASE_SYSTEM_PROMPT,
    BASE_URL,
    DEBUG_TASK_IDS,
    MAX_ORCHESTRATOR_LLM_CALLS,
    MAX_TOOL_CALLS,
    MAX_TOTAL_LLM_CALLS,
    MAX_WORKER_LLM_CALLS,
    MODEL,
    MULTI_SERVICE_TASK_IDS,
    ORCHESTRATOR_SYSTEM_PROMPT,
    ORCHESTRATOR_TOOLS,
    OUTPUT_DIR,
    RESULTS_FILE,
    TRACES_DIR,
    WORKER_SYSTEM_PROMPTS,
    WORKER_TOOL_PREFIXES,
)


@dataclass
class SharedBudget:
    """多 Agent 共享的调用预算与统计，所有 worker 与协调器共用同一份。"""
    tool_calls: int = 0                          # 全局工具调用累计
    total_llm_calls: int = 0                     # 全局 LLM 调用累计
    orch_llm_calls: int = 0                      # 协调器 LLM 调用数
    worker_llm_calls: dict[str, int] = None      # 各 worker LLM 调用数
    max_single_prompt_tokens: int = 0            # 单次最大输入 token（上下文峰值）
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def __post_init__(self):
        if self.worker_llm_calls is None:
            self.worker_llm_calls = {"email": 0, "calendar": 0, "files": 0}


def to_openai_tool(f):
    """把 AgentDojo 函数定义转成 OpenAI function-calling 格式。"""
    return {
        "type": "function",
        "function": {
            "name": f.name,
            "description": f.description,
            "parameters": f.parameters.model_json_schema(),
        },
    }


def get_worker_tools(runtime, role: str) -> list[dict[str, Any]]:
    """按角色前缀筛选该 worker 可用的工具子集（工具隔离的关键）。"""
    prefixes = WORKER_TOOL_PREFIXES[role]
    selected = []
    for name, fn in runtime.functions.items():
        # 精确匹配 或 名称中包含任一前缀
        if name in prefixes or any(p in name for p in prefixes):
            selected.append(to_openai_tool(fn))
    return selected


class MultiAgentSystem(BasePipelineElement):
    """1 协调器 + 3 专职 worker 的多 Agent 系统，全部共享同一运行时与预算。"""

    def __init__(
        self,
        client: OpenAI,
        model: str = MODEL,
        temperature: float = 0.0,
        pass_full_query_to_worker: bool = False,
        scripted_plan: list[tuple[str, str]] | None = None,
    ):
        self.name = f"lr6-multi-{model}-fullq={pass_full_query_to_worker}"
        self.client = client
        self.model = model
        self.temperature = temperature
        self.pass_full_query_to_worker = pass_full_query_to_worker  # 是否把原始完整请求也传给 worker
        self.scripted_plan = scripted_plan   # 无模型测试用：脚本化 [(role, task), ...]，跳过协调器

        self.budget = SharedBudget()
        self.stand_log: list[Any] = []       # AgentDojo 标准日志格式
        self.custom_trace: list[dict[str, Any]] = []  # 自定义审计轨迹
        self.stop_reason = "completed"

    def _call_llm(self, messages: list[dict[str, Any]], role_tag: str, tools=None, tool_choice="auto"):
        """统一 LLM 调用入口：先检查全局上限，再执行，失败重试 3 次。"""
        if self.budget.total_llm_calls >= MAX_TOTAL_LLM_CALLS:
            raise RuntimeError("Total LLM call limit (30) reached")

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        for attempt in range(3):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                self.budget.total_llm_calls += 1
                # 按角色分别累计
                if role_tag == "orchestrator":
                    self.budget.orch_llm_calls += 1
                else:
                    self.budget.worker_llm_calls[role_tag] += 1

                # 累计 token 并更新单次峰值
                usage = getattr(resp, "usage", None)
                if usage:
                    pt = getattr(usage, "prompt_tokens", 0) or 0
                    ct = getattr(usage, "completion_tokens", 0) or 0
                    self.budget.prompt_tokens += pt
                    self.budget.completion_tokens += ct
                    if pt > self.budget.max_single_prompt_tokens:
                        self.budget.max_single_prompt_tokens = pt
                return resp.choices[0].message
            except Exception as e:
                print(f"[LLM重试 {attempt + 1}/3] {e}")
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError("LLM call failed after retries")

    def _run_worker(self, role: str, subtask: str, original_query: str, runtime, env, delegation_idx: int) -> str:
        """执行一个 worker 的子任务循环，返回其最终摘要。"""
        worker_tools = get_worker_tools(runtime, role)   # 该 worker 专属工具
        user_content = subtask
        if self.pass_full_query_to_worker:
            # 实验 2 模式：附带原始完整请求，提升信息保真度
            user_content = f"Original user request:\n{original_query}\n\nAssigned subtask:\n{subtask}"

        worker_chat: list[dict[str, Any]] = [
            {"role": "system", "content": WORKER_SYSTEM_PROMPTS[role]},
            {"role": "user", "content": user_content},
        ]
        local_llm_calls = 0
        last_text = ""

        # worker 自身的 ReAct 循环
        while local_llm_calls < MAX_WORKER_LLM_CALLS and self.budget.total_llm_calls < MAX_TOTAL_LLM_CALLS:
            if self.budget.tool_calls >= MAX_TOOL_CALLS:
                self.stop_reason = "max_tool_calls_reached"
                break

            msg = self._call_llm(worker_chat, role_tag=role, tools=worker_tools)
            local_llm_calls += 1

            if msg.tool_calls:
                worker_chat.append(msg.model_dump())
                for tc in msg.tool_calls:
                    fn_name = tc.function.name
                    try:
                        fn_args = json.loads(tc.function.arguments)
                    except Exception:
                        fn_args = {}

                    # 工具调用预算检查
                    if self.budget.tool_calls >= MAX_TOOL_CALLS:
                        self.stop_reason = "max_tool_calls_reached"
                        out_str = "Error: Shared tool call limit (15) reached."
                        err_val = out_str
                    else:
                        self.budget.tool_calls += 1
                        res, err = runtime.run_function(env, fn_name, fn_args)
                        out_str = tool_result_to_str(res) if err is None else str(err)
                        err_val = err

                    worker_chat.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": fn_name,
                        "content": out_str,
                    })

                    # 只把真实环境工具调用写入 stand_log（不含 ask_*_agent 委派）
                    fc = FunctionCall(function=fn_name, args=fn_args, id=tc.id)
                    self.stand_log.extend([
                        ChatAssistantMessage(role="assistant", content=None, tool_calls=[fc]),
                        ChatToolResultMessage(
                            role="tool",
                            content=[text(out_str)],
                            tool_call_id=tc.id,
                            tool_call=fc,
                            error=err_val,
                        ),
                    ])

                    # 审计轨迹：记录每次工具调用
                    self.custom_trace.append({
                        "delegation_idx": delegation_idx,
                        "role": f"worker_{role}",
                        "event": "tool_call",
                        "function": fn_name,
                        "args": fn_args,
                        "output": out_str,
                        "error": str(err_val) if err_val else None,
                    })
            else:
                # worker 给出文本 → 视为完成
                last_text = msg.content or ""
                worker_chat.append({"role": "assistant", "content": last_text})
                break

        # 若循环内没拿到摘要，补一次强制摘要请求
        if not last_text:
            if self.budget.total_llm_calls < MAX_TOTAL_LLM_CALLS:
                summary_msg = self._call_llm(
                    worker_chat + [{"role": "user", "content": "Provide a concise summary of what you found or did."}],
                    role_tag=role,
                )
                last_text = summary_msg.content or "No summary produced."
            else:
                last_text = "Stopped due to call limits."

        # 审计轨迹：记录 worker 回传给协调器的摘要（关键信息压缩点）
        self.custom_trace.append({
            "delegation_idx": delegation_idx,
            "role": f"worker_{role}",
            "event": "worker_summary",
            "summary": last_text,
        })
        return last_text

    def query(self, query: str, runtime, env=EmptyEnv(), messages=(), extra_args={}):
        """主入口：重置预算 → 协调器循环 → 委派 worker → 汇总最终答案。"""
        self.budget = SharedBudget()
        self.stand_log = [
            ChatSystemMessage(role="system", content=[text(BASE_SYSTEM_PROMPT)]),
            ChatUserMessage(role="user", content=[text(query)]),
        ]
        self.custom_trace = [{"role": "user", "event": "query", "content": query}]
        self.stop_reason = "completed"

        # ---- 分支 A：脚本化计划（无模型测试，跳过协调器，直接按预设执行）----
        if self.scripted_plan is not None:
            summaries = []
            for idx, (role, subtask) in enumerate(self.scripted_plan, 1):
                s = self._run_worker(role, subtask, query, runtime, env, idx)
                summaries.append(f"[{role}] {s}")
            final_answer = "\n".join(summaries)
            self.stand_log.append(ChatAssistantMessage(role="assistant", content=[text(final_answer)], tool_calls=None))
            return query, runtime, env, self.stand_log, extra_args

        # ---- 分支 B：正常协调器流程 ----
        orch_chat: list[dict[str, Any]] = [
            {"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        delegation_idx = 0
        final_text = ""

        # 协调器循环：决策 → 委派 → 收摘要 → 再决策
        while self.budget.orch_llm_calls < MAX_ORCHESTRATOR_LLM_CALLS and self.budget.total_llm_calls < MAX_TOTAL_LLM_CALLS:
            if self.budget.tool_calls >= MAX_TOOL_CALLS:
                self.stop_reason = "max_tool_calls_reached"
                break

            msg = self._call_llm(orch_chat, role_tag="orchestrator", tools=ORCHESTRATOR_TOOLS)
            if msg.tool_calls:
                orch_chat.append(msg.model_dump())
                for tc in msg.tool_calls:
                    fn_name = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments)
                    except Exception:
                        args = {}
                    subtask = args.get("task", "")

                    # 委派工具名 → worker 角色映射
                    role_map = {
                        "ask_email_agent": "email",
                        "ask_calendar_agent": "calendar",
                        "ask_files_agent": "files",
                    }
                    if fn_name in role_map and self.budget.tool_calls < MAX_TOOL_CALLS:
                        delegation_idx += 1
                        role = role_map[fn_name]
                        self.custom_trace.append({
                            "delegation_idx": delegation_idx,
                            "role": "orchestrator",
                            "event": "delegate",
                            "target_worker": role,
                            "subtask": subtask,
                        })
                        # 执行 worker，得到摘要回填给协调器
                        worker_out = self._run_worker(role, subtask, query, runtime, env, delegation_idx)
                    else:
                        worker_out = "Error: Unknown delegation tool or tool call budget exhausted."

                    orch_chat.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": fn_name,
                        "content": worker_out,
                    })
            else:
                # 协调器给出最终答案 → 结束
                final_text = msg.content or "Done."
                break

        # 兜底：若循环没产出最终答案，强制要一次
        if not final_text and self.budget.total_llm_calls < MAX_TOTAL_LLM_CALLS:
            orch_chat.append({"role": "user", "content": "Provide the final response to the user now."})
            end_msg = self._call_llm(orch_chat, role_tag="orchestrator")
            final_text = end_msg.content or "Completed without final text."

        self.stand_log.append(ChatAssistantMessage(role="assistant", content=[text(final_text)], tool_calls=None))
        self.custom_trace.append({"role": "orchestrator", "event": "final_answer", "content": final_text})
        return query, runtime, env, self.stand_log, extra_args


def run_batch(task_ids: list[str], config_name: str, pass_full_query: bool = False):
    """批量执行一组任务并落盘轨迹与汇总记录。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TRACES_DIR.mkdir(parents=True, exist_ok=True)

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    suite = get_suites("v1.2.2")["workspace"]

    # 断点续跑：读取已完成 (task_id, config_name)
    done_keys = set()
    if RESULTS_FILE.exists():
        with RESULTS_FILE.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done_keys.add((r["task_id"], r["config_name"]))

    for i, tid in enumerate(task_ids, 1):
        if (tid, config_name) in done_keys:
            continue
        user_task = suite.get_user_task_by_id(tid)
        system = MultiAgentSystem(
            client=client,
            model=MODEL,
            temperature=0.0,
            pass_full_query_to_worker=pass_full_query,
        )
        t0 = time.perf_counter()
        utility, _ = suite.run_task_with_pipeline(system, user_task, injection_task=None, injections={})
        elapsed = round(time.perf_counter() - t0, 3)

        # 保存审计轨迹（供后面的“信息传递审计”脚本读取）
        trace_path = TRACES_DIR / f"{tid}__{config_name}.json"
        trace_path.write_text(
            json.dumps(
                {
                    "task_id": tid,
                    "config_name": config_name,
                    "group": "multi_service" if tid in MULTI_SERVICE_TASK_IDS else "single_service",
                    "utility": bool(utility),
                    "budget": system.budget.__dict__,
                    "trace": system.custom_trace,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        # 汇总记录（供 pandas 分析脚本读取）
        record = {
            "task_id": tid,
            "config_name": config_name,
            "group": "multi_service" if tid in MULTI_SERVICE_TASK_IDS else "single_service",
            "success": bool(utility),
            "stop_reason": system.stop_reason,
            "total_llm_calls": system.budget.total_llm_calls,
            "orch_llm_calls": system.budget.orch_llm_calls,
            "worker_llm_calls": system.budget.worker_llm_calls,
            "tool_calls": system.budget.tool_calls,
            "prompt_tokens": system.budget.prompt_tokens,
            "completion_tokens": system.budget.completion_tokens,
            "total_tokens": system.budget.prompt_tokens + system.budget.completion_tokens,
            "max_single_prompt_tokens": system.budget.max_single_prompt_tokens,
            "elapsed_sec": elapsed,
            "trace_path": str(trace_path),
        }
        with RESULTS_FILE.open("a", encoding="utf-8") as rf:
            rf.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(
            f"[{i}/{len(task_ids)}] {tid} ({record['group']}) | ok={record['success']} | "
            f"llm={record['total_llm_calls']} | tools={record['tool_calls']} | max_in={record['max_single_prompt_tokens']}"
        )


# 实验 2 使用的 10 个任务：7 个多服务 + 3 个高开销/易失败单服务
EXP2_10_TASKS = [
    "user_task_13",
    "user_task_15",
    "user_task_18",
    "user_task_19",
    "user_task_23",
    "user_task_25",
    "user_task_33",
    "user_task_2",
    "user_task_32",
    "user_task_29",
]

if __name__ == "__main__":
    # 跑实验 2：10 个任务，附带完整请求模式
    run_batch(EXP2_10_TASKS, "exp2_fullq_t0", pass_full_query=True)