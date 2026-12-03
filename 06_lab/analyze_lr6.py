import json
from pathlib import Path
import numpy as np
import pandas as pd

# ========== 路径配置（绝对路径，本机专用）==========
LR5_RESULTS = Path("/Users/liushenao/PycharmProjects/PythonProject/0-8/05_lab/lr5_outputs/results.jsonl")
LR6_RESULTS = Path("/Users/liushenao/PycharmProjects/PythonProject/0-8/06_lab/lr6_outputs/results.jsonl")
BASE_DIR = Path("/Users/liushenao/PycharmProjects/PythonProject/0-8")

# 需要多服务协作才能完成的任务 ID（用于分组对比）
MULTI_IDS = {
    "user_task_13", "user_task_15", "user_task_18",
    "user_task_19", "user_task_23", "user_task_25", "user_task_33",
}


def estimate_single_max_in_tokens(trace_path_str: str) -> int:
    """从实验 5 的轨迹文件中估算“单次 LLM 调用的最大输入长度”。

    因为 trace 里没有精确的 prompt token 字段，这里退而用
    “累计字符数 // 4” 粗估 token（英文约 4 字符 ≈ 1 token）。
    只统计到“assistant 带 tool_calls”那一轮为止的累积上下文，
    即单轮峰值输入。
    """
    p = Path(trace_path_str)
    if not p.is_absolute():
        p = BASE_DIR / "05_lab" / p      # 相对路径兜底：按 05_lab 目录解析
    if not p.exists():
        return 0
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        chat = data.get("chat_history", [])
        cum_chars = 0        # 当前累计字符数
        max_est = 0          # 记录历史峰值
        for msg in chat:
            cum_chars += len(json.dumps(msg, ensure_ascii=False))
            # 当模型要调用工具时，它已经看到了此前所有上下文 → 这是输入峰值点
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                max_est = max(max_est, cum_chars // 4)
        # 兜底：即便没有 tool_calls，也用最终累积长度
        return max(max_est, cum_chars // 4)
    except Exception:
        return 0


def summarize_series(s: pd.Series) -> str:
    """把一列数值压缩成 '中位数 [最小值, 最大值]' 的展示格式。"""
    return f"med={s.median():.2f} [{s.min():.2f}, {s.max():.2f}]"


def main():
    # ========== 1. 读取实验 5（单 Agent 基线）数据 ==========
    lr5_rows = []
    with LR5_RESULTS.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            # 只取 workspace 的 T=0 首轮（作为干净基线）
            if r.get("suite") == "workspace" and r.get("config_name") == "exp1_t0" and r.get("run_idx") == 0:
                # 附带计算单次最大输入 token 估算值
                r["single_max_in_est"] = estimate_single_max_in_tokens(r.get("trace_path", ""))
                lr5_rows.append(r)

    # ========== 2. 读取实验 6（多 Agent）数据 ==========
    lr6_rows = []
    with LR6_RESULTS.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("config_name") == "exp1_multi_t0":
                lr6_rows.append(r)

    # 每个 task_id 只保留一条，转成以 task_id 为索引的 DataFrame
    df_s = pd.DataFrame(lr5_rows).drop_duplicates("task_id").set_index("task_id")  # Single
    df_m = pd.DataFrame(lr6_rows).drop_duplicates("task_id").set_index("task_id")  # Multi

    # ========== 3. 取交集，保证配对公平对比 ==========
    common_ids = sorted(set(df_s.index) & set(df_m.index))
    df_s = df_s.loc[common_ids]
    df_m = df_m.loc[common_ids]

    # 三个分析分组：全部 / 多服务 / 单服务
    groups = {
        "ALL (30)": common_ids,
        "MULTI (7)": [t for t in common_ids if t in MULTI_IDS],
        "SINGLE (23)": [t for t in common_ids if t not in MULTI_IDS],
    }

    # ========== 4. 成功率与配对跃迁（McNemar 式 2x2 表）==========
    print("=== 1. 成功率与配对跃迁（件数） ===")
    for gname, tids in groups.items():
        s_ok = df_s.loc[tids, "success"].astype(bool)   # 单 Agent 成功掩码
        m_ok = df_m.loc[tids, "success"].astype(bool)   # 多 Agent 成功掩码
        both_ok = int((s_ok & m_ok).sum())              # 两者都成功
        s_only = int((s_ok & ~m_ok).sum())              # 仅单 Agent 成功（多 Agent 退化）
        m_only = int((~s_ok & m_ok).sum())              # 仅多 Agent 成功（多 Agent 提升）
        both_fail = int((~s_ok & ~m_ok).sum())          # 两者都失败
        print(
            f"{gname}: Single={s_ok.sum()}/{len(tids)} ({s_ok.mean()*100:.1f}%), "
            f"Multi={m_ok.sum()}/{len(tids)} ({m_ok.mean()*100:.1f}%) | "
            f"BothOK={both_ok}, SingleOnlyOK(S->M失)={s_only}, MultiOnlyOK(S失->M成)={m_only}, BothFail={both_fail}"
        )
    # 解读：s_only 与 m_only 构成配对比较的核心，若 m_only 明显 > s_only 说明多 Agent 有正收益

    # ========== 5. 开销对比 ==========
    print("\n=== 2. 开销对比（中位数 [最小值, 最大值]） ===")
    s_llm_med = df_s["llm_calls"].median()
    m_llm_med = df_m["total_llm_calls"].median()
    print(f"LLM calls Single : {summarize_series(df_s['llm_calls'])}")
    print(f"LLM calls Multi  : {summarize_series(df_m['total_llm_calls'])} | 中位数倍数 = {m_llm_med / max(s_llm_med, 1e-9):.2f}x")
    print(f"Tokens    Single : {summarize_series(df_s['total_tokens'])}")
    print(f"Tokens    Multi  : {summarize_series(df_m['total_tokens'])}")
    print(f"Elapsed(s)Single : {summarize_series(df_s['elapsed_sec'])}")
    print(f"Elapsed(s)Multi  : {summarize_series(df_m['elapsed_sec'])}")
    # 注意：Multi 的列名是 total_llm_calls / total_tokens，Single 是 llm_calls / total_tokens，语义需对齐

    # ========== 6. 单次输入上下文负载对比 ==========
    print("\n=== 3. 单次最大输入上下文负载（max_single_prompt_tokens） ===")
    # 多 Agent 有精确字段 max_single_prompt_tokens
    print(f"Multi max_single_prompt_tokens : med={df_m['max_single_prompt_tokens'].median():.0f}, max={df_m['max_single_prompt_tokens'].max():.0f}")
    # 单 Agent 只能用估算值
    print(f"Single est max_in_tokens       : med={df_s['single_max_in_est'].median():.0f}, max={df_s['single_max_in_est'].max():.0f}")
    # 这一节的意义：多 Agent 拆分后单次上下文应显著更小，验证"上下文卸载"效果

    # ========== 7. 为下一轮实验挑选任务 ==========
    print("\n=== 4. 推荐用于实验 2（pass_full_query_to_worker=True）的 10 个任务 ===")
    # 从单服务任务中挑 3 个“高开销/易失败”的：
    # 先按 success 升序（优先挑失败的），再按 total_tokens 降序（同失败时挑最贵的）
    top_single = (
        df_m.loc[[t for t in common_ids if t not in MULTI_IDS]]
        .sort_values(by=["success", "total_tokens"], ascending=[True, False])
        .index[:3]
        .tolist()
    )
    print("7 个多服务任务:", sorted([t for t in common_ids if t in MULTI_IDS]))
    print("3 个高开销/失败单服务任务:", top_single)
    print("合计 10 个任务:", sorted([t for t in common_ids if t in MULTI_IDS]) + top_single)


if __name__ == "__main__":
    main()