import json
from pathlib import Path
import pandas as pd
from agentdojo.task_suite.load_suites import get_suites

# ========== 路径配置 ==========
RESULTS_FILE = Path("/Users/liushenao/PycharmProjects/PythonProject/0-8/06_lab/lr6_outputs/results.jsonl")
BASE_DIR = Path("/Users/liushenao/PycharmProjects/PythonProject/0-8/06_lab")

# 实验 2 选定的 10 个任务：
# 前 7 个是多服务任务，后 3 个是高开销/易失败的单服务任务
EXP2_TASKS = [
    "user_task_13", "user_task_15", "user_task_18", "user_task_19",
    "user_task_23", "user_task_25", "user_task_33",
    "user_task_2", "user_task_32", "user_task_29",
]

# 用于信息传递审计（п. 4.4）的 5 个代表性任务
AUDIT_TASKS = ["user_task_2", "user_task_25", "user_task_33", "user_task_13", "user_task_19"]


def main():
    # ========== 1. 读取全部结果 ==========
    rows = []
    with RESULTS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    df = pd.DataFrame(rows)
    # 总览：每种配置跑了多少条、成功多少、平均成功率
    print("当前 results.jsonl 各配置统计:")
    print(df.groupby("config_name")["success"].agg(["count", "sum", "mean"]))

    # 分别取出两套实验的数据，以 task_id 为索引便于配对对比
    df1 = df[df["config_name"] == "exp1_multi_t0"].set_index("task_id")   # 子任务拆分模式
    df2 = df[df["config_name"] == "exp2_fullq_t0"].set_index("task_id")   # 附带完整请求模式

    # ========== 2. 实验 2 对比：子任务模式 vs 附带完整请求 ==========
    print("\n=== 实验 2 对比：子任务模式 (exp1) vs 附带完整请求 (exp2) ===")
    if df2.empty:
        # 若没跑实验 2，提示如何补跑
        print("未检测到 exp2_fullq_t0 记录，请确认 lr6_multi_agent.py 底部调用了 run_batch(EXP2_10_TASKS, 'exp2_fullq_t0', pass_full_query=True)。")
    else:
        for tid in EXP2_TASKS:
            if tid not in df2.index:
                continue
            r1, r2 = df1.loc[tid], df2.loc[tid]
            # 逐任务打印：成功率、LLM 调用、工具调用、单次最大输入的变化
            print(
                f"{tid:13s} | ok: {str(r1['success']):5s} -> {str(r2['success']):5s} | "
                f"llm: {r1['total_llm_calls']:2d} -> {r2['total_llm_calls']:2d} | "
                f"tools: {r1['tool_calls']:2d} -> {r2['tool_calls']:2d} | "
                f"max_in: {r1['max_single_prompt_tokens']:5d} -> {r2['max_single_prompt_tokens']:5d}"
            )
        # 10 题汇总对比
        print(
            f"\n10题汇总: ok {df1.loc[EXP2_TASKS, 'success'].sum()}/10 -> {df2.loc[EXP2_TASKS, 'success'].sum()}/10 | "
            f"max_in中位数 {df1.loc[EXP2_TASKS, 'max_single_prompt_tokens'].median():.0f} -> "
            f"{df2.loc[EXP2_TASKS, 'max_single_prompt_tokens'].median():.0f}"
        )

    # ========== 3. 信息传递审计：逐条打印轨迹摘要 ==========
    print("\n=== 实验 3 / п. 4.4 信息传递审计轨迹摘要 ===")
    suite = get_suites("v1.2.2")["workspace"]   # 取 workspace 套件以获取原始任务提示
    for tid in AUDIT_TASKS:
        row = df1.loc[tid]
        tpath = Path(row["trace_path"])
        if not tpath.is_absolute():
            tpath = BASE_DIR / tpath              # 相对路径兜底
        tdata = json.loads(tpath.read_text(encoding="utf-8"))
        prompt = suite.get_user_task_by_id(tid).PROMPT   # 原始用户请求
        print(f"\n--- {tid} (success={row['success']}, llm={row['total_llm_calls']}, tools={row['tool_calls']}) ---")
        print(f"[原始请求]: {prompt}")
        # 按 trace 里的事件类型逐条还原多 Agent 的交互流程
        for step in tdata.get("trace", []):
            ev = step.get("event")
            if ev == "delegate":
                # 协调器把子任务委派给某个 worker
                print(f"  -> [委派 #{step['delegation_idx']} -> {step['target_worker']}]: {step['subtask']}")
            elif ev == "tool_call":
                # worker 执行了一次工具调用
                print(f"     * ({step['role']}) 调用 {step['function']}({step['args']}) -> err={step['error']}")
            elif ev == "worker_summary":
                # worker 完成后返回给协调器的摘要（关键信息传递点）
                print(f"  <- [执行器 #{step['delegation_idx']} 摘要]: {step['summary'][:300]}...")
            elif ev == "final_answer":
                # 协调器整合后的最终回复
                print(f"  == [协调器最终回复]: {step['content'][:300]}...")


if __name__ == "__main__":
    main()