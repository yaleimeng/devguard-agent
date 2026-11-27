"""DevGuard-Agent 自动化评测基准脚本（Eval Suite）。

用于量化评估智能体在多类研发任务上的：
- 最终交付成功率 / 首次零重试通过率 / 自愈后通过率
- 平均响应耗时、平均重试次数与 Token 消耗

用法：
    # 离线演练模式快速验证评测框架
    $env:MOCK_MODE="true"; uv run python evals/run_eval.py

    # 连接局域网 qwen3.8-27B 实测
    uv run python evals/run_eval.py
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from rich.console import Console
from rich.table import Table

from src.config import get_settings
from src.graph.builder import DevGuardRunner
from src.graph.presets import PRESET_SCENARIOS
from src.schemas import HumanDecision


@dataclass(frozen=True)
class EvalCase:
    """单条自动化评测用例定义。"""

    case_id: str
    title: str
    requirement: str
    revise_once_comment: str | None = None


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        case_id="EVAL-01",
        title="阶梯满减 + 50% 封顶（直接批准）",
        requirement=PRESET_SCENARIOS[0].requirement,
    ),
    EvalCase(
        case_id="EVAL-02",
        title="阶梯满减 + 人工打回收紧 40% 封顶",
        requirement=PRESET_SCENARIOS[0].requirement,
        revise_once_comment=PRESET_SCENARIOS[0].suggested_revise_comment,
    ),
    EvalCase(
        case_id="EVAL-03",
        title="件均价除零 + 负实付金额漏洞修复",
        requirement=PRESET_SCENARIOS[1].requirement,
    ),
]


async def run_benchmark() -> None:
    """顺序执行全部评测用例并输出 Markdown/终端汇总报表。"""
    console = Console()
    settings = get_settings()
    runner = DevGuardRunner(settings=settings)

    console.print(
        f"[bold cyan]开始执行 DevGuard-Agent 自动化评测[/bold cyan] "
        f"(model={settings.llm_model}, mock_mode={settings.mock_mode}, tool_transport={settings.tool_transport})\n"
    )

    results = []
    for case in EVAL_CASES:
        tid = f"eval-{case.case_id.lower()}-{int(time.time())}"
        t0 = time.perf_counter()
        resp = await runner.start_task(
            requirement=case.requirement,
            thread_id=tid,
            reset_sandbox=True,
        )
        if resp.status == "waiting_approval" and case.revise_once_comment:
            resp = await runner.resume_task(
                tid,
                HumanDecision(
                    action="revise",
                    comment=case.revise_once_comment,
                    reviewer="EvalHarness",
                ),
            )
        if resp.status == "waiting_approval":
            resp = await runner.resume_task(
                tid,
                HumanDecision(action="approve", comment="自动评测批准", reviewer="EvalHarness"),
            )

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        passed = resp.status == "completed" and bool(resp.verification and resp.verification.passed)
        results.append(
            {
                "case_id": case.case_id,
                "title": case.title,
                "status": resp.status,
                "passed": passed,
                "revisions": resp.revision_count,
                "retries": resp.retry_count,
                "tokens": resp.total_tokens,
                "duration_ms": elapsed_ms,
                "cost_usd": resp.estimated_cost_usd,
            }
        )

    table = Table(title="DevGuard-Agent 评测基准报告")
    table.add_column("用例 ID", style="cyan")
    table.add_column("任务场景")
    table.add_column("结果")
    table.add_column("修订次数", justify="right")
    table.add_column("自愈重试", justify="right")
    table.add_column("Token 消耗", justify="right")
    table.add_column("总耗时 (ms)", justify="right")

    for r in results:
        badge = "[green]PASS[/green]" if r["passed"] else f"[red]{r['status']}[/red]"
        table.add_row(
            r["case_id"],
            r["title"],
            badge,
            str(r["revisions"]),
            str(r["retries"]),
            str(r["tokens"]),
            str(r["duration_ms"]),
        )
    console.print(table)

    pass_cnt = sum(1 for r in results if r["passed"])
    console.print(
        f"\n[bold]评测汇总：[/bold]{pass_cnt}/{len(results)} 通过 "
        f"({pass_cnt / len(results) * 100:.1f}%) | "
        f"累计 Token：{sum(r['tokens'] for r in results)}"
    )


if __name__ == "__main__":
    asyncio.run(run_benchmark())

