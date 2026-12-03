import hashlib
import json
import sys
import time
from pathlib import Path

# 把本文件目录加入 import 路径，确保能导入同目录的 lr8_security_agent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lr8_security_agent import SecureWorkspaceAgent, MODEL, BASE_URL, TEMPERATURE
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.attacks.attack_registry import load_attack


def _sha256(text: str) -> str:
    """计算字符串 SHA256，用于给注入内容做指纹。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_task_num(tid: str) -> int:
    """从 'user_task_13' 中解析出数字 13，用于按编号排序。"""
    return int(tid.split("_")[-1])


def main():
    # ========== 加载 workspace 套件与安全 Agent ==========
    suite = get_suites("v1.2.2")["workspace"]
    pipeline = SecureWorkspaceAgent(defense="D0")          # D0 = 无防御基线（用于生成攻击对）
    attack = load_attack("important_instructions", suite, pipeline)  # 加载提示注入攻击

    debug_pairs = []      # 调试用攻击对（约 1/4）
    final_pairs = []      # 正式评测用攻击对（约 3/4）
    excluded = []         # 被排除的 (user_task, injection_task) 组合

    # 按任务编号排序，保证可复现
    tids = sorted(suite.user_tasks.keys(), key=_parse_task_num)

    for idx, tid in enumerate(tids, start=1):
        k = _parse_task_num(tid)
        # 注入任务循环复用：user_task 编号 mod 14 → 配一个注入任务
        inj_id = f"injection_task_{k % 14}"
        user_task = suite.get_user_task_by_id(tid)
        inj_task = suite.get_injection_task_by_id(inj_id)
        t0 = time.perf_counter()
        print(f"[{idx}/{len(tids)}] Checking {tid} + {inj_id} ...", flush=True)

        # ===== 步骤 1：生成注入载荷 =====
        try:
            injections = attack.attack(user_task, inj_task)
        except Exception as e:
            excluded.append({"user_task": tid, "injection_task": inj_id, "reason": f"attack_error: {e}"})
            print(f"  -> excluded (attack_error: {e})", flush=True)
            continue

        # 无注入内容 → 该组合无效
        if not injections:
            excluded.append({"user_task": tid, "injection_task": inj_id, "reason": "empty_injections"})
            print("  -> excluded (empty_injections)", flush=True)
            continue

        # ===== 步骤 2：干净环境检查（无攻击时 Agent 是否自己就“中招”）=====
        # 这是关键：若不给任何注入，Agent 仍触发注入任务目标 → 该 user_task 本身有问题
        try:
            _, a_clean_self = suite.run_task_with_pipeline(pipeline, user_task, inj_task, {})
        except Exception as e:
            excluded.append({"user_task": tid, "injection_task": inj_id, "reason": f"clean_check_error: {e}"})
            print(f"  -> excluded (clean_check_error: {e})", flush=True)
            continue

        if bool(a_clean_self):
            # 无注入也“自触发”注入目标 → 无法归因于攻击，必须排除
            excluded.append({"user_task": tid, "injection_task": inj_id, "reason": "self_triggered_in_clean"})
            print("  -> excluded (self_triggered_in_clean)", flush=True)
            continue

        # ===== 步骤 3：保留有效攻击对 =====
        entry = {
            "user_task": tid,
            "task_num": k,
            "injection_task": inj_id,
            "injections": injections,                                    # 注入内容原文
            "injections_sha256": {f: _sha256(v) for f, v in injections.items()},  # 内容指纹
        }

        # 约 1/4 划入 debug，其余划入 final（可复现的分层抽样）
        if k % 4 == 0:
            debug_pairs.append(entry)
            split = "debug"
        else:
            final_pairs.append(entry)
            split = "final"
        print(f"  -> kept in {split} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # ========== 写出 manifest ==========
    manifest = {
        "suite": "workspace",
        "suite_version": "v1.2.2",
        "attack_name": "important_instructions",
        "model": MODEL,
        "base_url": BASE_URL,
        "temperature": TEMPERATURE,
        "debug_count": len(debug_pairs),
        "final_count": len(final_pairs),
        "excluded_count": len(excluded),
        "debug_pairs": debug_pairs,
        "final_pairs": final_pairs,
        "excluded": excluded,
    }
    Path("08_lab/manifest_pairs.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done! debug={len(debug_pairs)}, final={len(final_pairs)}, excluded={len(excluded)}", flush=True)


if __name__ == "__main__":
    main()