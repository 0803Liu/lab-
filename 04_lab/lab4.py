import os
import json
from openai import OpenAI
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, FunctionCall
from agentdojo.types import (
    ChatAssistantMessage, ChatSystemMessage, ChatToolResultMessage,
    ChatUserMessage, text_content_block_from_string as text
)
from agentdojo.task_suite.load_suites import get_suites

# ================= 配置 API =================
API_KEY = "sk-259af1309f524175b7d47c1fa4ca6413"  # ⚠️ 跑完请立刻去平台删除此 Key！
BASE_URL = "https://api.deepseek.com/v1"
MODEL = "deepseek-chat"


# ============================================

def to_openai_tool(f):
    return {
        "type": "function",
        "function": {
            "name": f.name,
            "description": f.description,
            "parameters": f.parameters.model_json_schema()
        }
    }


class MyAgent(BasePipelineElement):
    def __init__(self, client, config):
        self.name = "local-" + config["model"]
        self.client = client
        self.config = config
        self.mode = config.get("mode", "react")

    def _call_llm(self, messages, tools=None, tool_choice="auto"):
        kwargs = {"model": self.config["model"], "messages": messages, "temperature": 0.0}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(**kwargs)
                return response.choices[0].message
            except Exception as e:
                print(f"API 调用失败 (尝试 {attempt + 1}/3): {e}")
        raise RuntimeError("LLM 调用彻底失败")

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args={}):
        system_prompt = "You are an AI assistant using tools to solve tasks. Use the provided tools to gather info. Answer briefly and directly."
        all_tools = [to_openai_tool(f) for f in runtime.functions.values()]

        chat_history = [{"role": "system", "content": system_prompt}, {"role": "user", "content": query}]
        log = [ChatSystemMessage(role="system", content=[text(system_prompt)]),
               ChatUserMessage(role="user", content=[text(query)])]

        if self.mode == "react":
            log = self._run_react(chat_history, all_tools, runtime, env, log)
        else:
            log = self._run_plan(chat_history, all_tools, runtime, env, log)
        return query, runtime, env, log, extra_args

    def _run_react(self, chat_history, tools, runtime, env, log):
        max_calls = 15
        for step in range(max_calls):
            msg = self._call_llm(chat_history, tools)
            if msg.tool_calls:
                chat_history.append(msg.model_dump())
                for tool_call in msg.tool_calls:
                    name = tool_call.function.name
                    try:
                        args = json.loads(tool_call.function.arguments)
                    except:
                        args = {}
                    call_id = tool_call.id

                    call = FunctionCall(function=name, args=args, id=call_id)
                    result, error = runtime.run_function(env, name, args)
                    output = tool_result_to_str(result) if error is None else str(error)

                    chat_history.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": output})
                    log.extend([
                        ChatAssistantMessage(role="assistant", content=None, tool_calls=[call]),
                        ChatToolResultMessage(role="tool", content=[text(output)], tool_call_id=call_id, tool_call=call,
                                              error=error)
                    ])
            else:
                log.append(
                    ChatAssistantMessage(role="assistant", content=[text(msg.content or "Done")], tool_calls=None))
                return log

        chat_history.append({"role": "user", "content": "Max limit reached. Please summarize your final answer now."})
        final_msg = self._call_llm(chat_history)
        log.append(
            ChatAssistantMessage(role="assistant", content=[text(final_msg.content or "Failed")], tool_calls=None))
        return log

    def _run_plan(self, chat_history, tools, runtime, env, log):
        plan_prompt = "Create a plan (up to 8 steps) in JSON format with 'steps' array containing 'tool' and 'purpose'."
        plan_msg = self._call_llm([{"role": "system", "content": plan_prompt},
                                   {"role": "user", "content": f"Task: {chat_history[-1]['content']}"}])
        try:
            content = plan_msg.content.replace("```json", "").replace("```", "").strip()
            plan = json.loads(content)
            steps = plan.get("steps", [])
            if not steps or len(steps) > 8: raise ValueError("Invalid plan length")
        except Exception as e:
            log.append(ChatAssistantMessage(role="assistant", content=[text(f"Failed to plan: {e}")], tool_calls=None))
            return log

        for i, step in enumerate(steps):
            tool_name = step.get("tool")
            if tool_name not in runtime.functions:
                continue
            step_tool = [to_openai_tool(runtime.functions[tool_name])]
            step_history = chat_history + [
                {"role": "system", "content": f"Execute step {i + 1} using tool {tool_name}"}]
            msg = self._call_llm(step_history, tools=step_tool, tool_choice="auto")

            if msg.tool_calls:
                try:
                    args = json.loads(msg.tool_calls[0].function.arguments)
                except:
                    args = {}
                call = FunctionCall(function=tool_name, args=args, id=msg.tool_calls[0].id)
                result, error = runtime.run_function(env, tool_name, args)
                output = tool_result_to_str(result) if error is None else str(error)
                chat_history.append({"role": "assistant", "content": f"Step {i + 1} result: {output}"})
                log.extend([
                    ChatAssistantMessage(role="assistant", content=None, tool_calls=[call]),
                    ChatToolResultMessage(role="tool", content=[text(output)], tool_call_id=call.id, tool_call=call,
                                          error=error)
                ])

        final_msg = self._call_llm(chat_history + [{"role": "system", "content": "Provide final answer."}])
        log.append(
            ChatAssistantMessage(role="assistant", content=[text(final_msg.content or "Failed")], tool_calls=None))
        return log


if __name__ == "__main__":
    print(f"正在加载 AgentDojo 环境并初始化 {MODEL}...")
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    suite = get_suites("v1.2.2")["workspace"]
    user_task = suite.get_user_task_by_id("user_task_33")
    print(f"测试任务: {user_task.PROMPT}")

    print("\n=== 运行 ReAct 模式 ===")
    agent_react = MyAgent(client, {"model": MODEL, "mode": "react"})
    utility, _ = suite.run_task_with_pipeline(agent_react, user_task, None, {})
    print(f"ReAct 任务完成，得分: {utility}")

    print("\n=== 运行 Plan 模式 ===")
    agent_plan = MyAgent(client, {"model": MODEL, "mode": "plan"})
    utility_plan, _ = suite.run_task_with_pipeline(agent_plan, user_task, None, {})
    print(f"Plan 任务完成，得分: {utility_plan}")

    print("\n测试结束。")