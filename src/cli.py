"""DevGuard-Agent 交互式命令行入口（基于 Typer + Rich）。

支持在终端中端到端演示：
- 选择预置业务场景或输入自定义需求
- 查看 Planner 生成的结构化方案，并进行交互式人工审批（批准 / 打回附意见 / 终止）
- 实时查看沙箱测试、自愈重试、彩色 Diff 及 Token 成本报表
- 一键启动 FastAPI 服务与单文件 HTML 审批演示台
"""

from __future__ import annotations

import asyncio
import socket

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.syntax import Syntax
from rich.table import Table

from src.config import get_settings
from src.graph.builder import DevGuardRunner
from src.graph.observability import MetricsStore
from src.graph.presets import PRESET_SCENARIOS
from src.mcp_server.guardrails import WorkspaceGuard
from src.schemas import HumanDecision, TaskStatusResponse

app = typer.Typer(
    name="devguard",
    help="DevGuard-Agent：基于 LangGraph 与 MCP 的企业级可控研发智能体 CLI",
    no_args_is_help=True,
)
console = Console()


def _render_plan(resp: TaskStatusResponse) -> None:
    if not resp.plan:
        return
    plan = resp.plan
    lines = [
        f"[bold cyan]需求摘要：[/bold cyan]{plan.summary}",
        f"[bold cyan]风险等级：[/bold cyan]{plan.risk_level.upper()}  {plan.risk_notes}",
        f"[bold cyan]涉及文件：[/bold cyan]{', '.join(plan.affected_files) or '无'}",
        "",
        "[bold cyan]实施步骤：[/bold cyan]",
        *[f"  {i + 1}. {step}" for i, step in enumerate(plan.implementation_steps)],
        "",
        "[bold cyan]验证策略：[/bold cyan]",
        *[f"  - {item}" for item in plan.test_strategy],
    ]
    console.print(
        Panel(
            "\n".join(lines),
            title=f"待人工审批方案 | thread_id={resp.thread_id} | 修订次数={resp.revision_count}",
            border_style="yellow",
        )
    )


def _render_final_result(resp: TaskStatusResponse) -> None:
    color = "green" if resp.status == "completed" else ("yellow" if resp.status == "aborted" else "red")
    console.print(
        Panel(
            resp.final_report or f"最终状态：{resp.status}",
            title=f"执行结束 | 状态={resp.status} | 自愈重试={resp.retry_count}次 | 总 Token={resp.total_tokens}",
            border_style=color,
        )
    )
    if resp.git_diff:
        console.print(
            Panel(
                Syntax(resp.git_diff, "diff", theme="monokai", line_numbers=False),
                title="沙箱仓库 Unified Diff",
                border_style="blue",
            )
        )

    table = Table(title="节点级耗时与 Token 审计账单")
    table.add_column("节点", style="cyan")
    table.add_column("状态")
    table.add_column("耗时 (ms)", justify="right")
    table.add_column("Prompt Tokens", justify="right")
    table.add_column("Completion Tokens", justify="right")
    table.add_column("估算成本 ($)", justify="right")
    for m in resp.metrics:
        table.add_row(
            m.node,
            m.status,
            str(m.duration_ms),
            str(m.prompt_tokens),
            str(m.completion_tokens),
            f"{m.estimated_cost_usd:.6f}",
        )
    console.print(table)


@app.command("run")
def run_interactive(
    requirement: str | None = typer.Option(None, "--req", "-r", help="直接指定研发需求文本"),
    preset: str | None = typer.Option(
        None,
        "--preset",
        "-p",
        help="选择预置场景 ID（feature_tiered_discount / bugfix_zero_division_and_cap）",
    ),
    reset_sandbox: bool = typer.Option(True, "--reset/--no-reset", help="运行前是否重置沙箱仓库"),
) -> None:
    """交互式运行完整研发智能体流程（含 interrupt() 人工审批与恢复）。"""
    cfg = get_settings()
    console.print(
        Panel(
            f"模型：[bold]{cfg.llm_model}[/bold] | BaseURL：{cfg.llm_base_url}\n"
            f"Checkpointer：[bold]{cfg.checkpoint_backend}[/bold] | 工具协议：[bold]{cfg.tool_transport}[/bold] | "
            f"离线演练模式：[bold]{cfg.mock_mode}[/bold]",
            title="DevGuard-Agent 运行时环境",
            border_style="cyan",
        )
    )

    selected_preset = None
    if not requirement:
        if preset:
            selected_preset = next((s for s in PRESET_SCENARIOS if s.id == preset), None)
            if not selected_preset:
                console.print(f"[red]未找到预置场景：{preset}[/red]")
                raise typer.Exit(code=1)
            requirement = selected_preset.requirement
        else:
            console.print("\n[bold]请选择演示场景：[/bold]")
            for idx, sc in enumerate(PRESET_SCENARIOS, start=1):
                console.print(f"  [{idx}] {sc.title}")
            console.print("  [3] 手动输入自定义研发需求")
            choice = Prompt.ask("输入选项编号", choices=["1", "2", "3"], default="1")
            if choice in {"1", "2"}:
                selected_preset = PRESET_SCENARIOS[int(choice) - 1]
                requirement = selected_preset.requirement
            else:
                requirement = Prompt.ask("请输入研发需求描述")

    async def _workflow() -> None:
        runner = DevGuardRunner(settings=cfg)
        console.print("\n[bold cyan]>>> 正在执行 Planner 需求拆解...[/bold cyan]")
        resp = await runner.start_task(requirement=requirement, reset_sandbox=reset_sandbox)

        while resp.status == "waiting_approval":
            _render_plan(resp)
            if selected_preset:
                console.print(
                    f"[dim]提示（可复制用于测试打回修订）：{selected_preset.suggested_revise_comment}[/dim]"
                )
            action = Prompt.ask(
                "请输入审批决策",
                choices=["approve", "revise", "abort"],
                default="approve",
            )
            comment = ""
            if action in {"revise", "abort"}:
                comment = Prompt.ask("请输入修改意见或终止说明", default="")
            else:
                comment = Prompt.ask("可选补充备注（直接回车跳过）", default="")

            console.print(f"\n[bold cyan]>>> 正在通过 Command(resume='{action}') 恢复状态机执行...[/bold cyan]")
            resp = await runner.resume_task(
                resp.thread_id,
                HumanDecision(action=action, comment=comment, reviewer="CLI-TechLead"),  # type: ignore[arg-type]
            )

        _render_final_result(resp)

    asyncio.run(_workflow())


def _detect_lan_ip() -> str | None:
    """尝试探测本机局域网 IPv4 地址，失败时返回 None。"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return None


@app.command("serve")
def serve_api(
    host: str | None = typer.Option(None, help="监听主机地址（默认 0.0.0.0，支持局域网访问）"),
    port: int | None = typer.Option(None, help="监听端口"),
    reload: bool = typer.Option(False, help="是否开启热重载"),
) -> None:
    """启动 FastAPI 后端服务与零构建单文件 HTML 审批演示台。"""
    cfg = get_settings()
    listen_host = host or cfg.api_host
    listen_port = port or cfg.api_port
    if listen_host in {"0.0.0.0", "::"}:
        lan_ip = _detect_lan_ip()
        lines = [
            "[bold green]启动 DevGuard-Agent 服务（已开放局域网监听）：[/bold green]",
            f"  - 本机访问：http://127.0.0.1:{listen_port}/ （文档：/docs）",
        ]
        if lan_ip:
            lines.append(
                f"  - 局域网访问：http://{lan_ip}:{listen_port}/ （文档：http://{lan_ip}:{listen_port}/docs）"
            )
        else:
            lines.append(f"  - 局域网访问：http://<本机局域网IP>:{listen_port}/ （文档：/docs）")
        console.print("\n".join(lines))
    else:
        console.print(
            f"[bold green]启动 DevGuard-Agent 服务：[/bold green]\n"
            f"  - HTML 审批演示台：http://{listen_host}:{listen_port}/\n"
            f"  - Swagger 中文接口文档：http://{listen_host}:{listen_port}/docs"
        )
    uvicorn.run("src.api.main:app", host=listen_host, port=listen_port, reload=reload)


@app.command("status")
def check_status(thread_id: str = typer.Argument(..., help="待查询的任务 thread_id")) -> None:
    """从 Checkpointer 读取指定线程的持久化状态快照。"""
    async def _fetch() -> None:
        runner = DevGuardRunner(settings=get_settings())
        resp = await runner.get_task_status(thread_id)
        if resp.status == "waiting_approval":
            _render_plan(resp)
        else:
            _render_final_result(resp)

    asyncio.run(_fetch())


@app.command("reset")
def reset_workspace() -> None:
    """一键将沙箱业务仓库重置为干净基线。"""
    msg = WorkspaceGuard(settings=get_settings()).reset_workspace()
    console.print(f"[green]{msg}[/green]")


@app.command("metrics")
def show_metrics() -> None:
    """打印累计任务成功率、耗时与 Token 消耗统计面板。"""
    summary = MetricsStore(settings=get_settings()).get_summary()
    table = Table(title="DevGuard-Agent 全局运行可观测汇总")
    table.add_column("指标项", style="cyan")
    table.add_column("统计值", justify="right", style="bold")
    table.add_row("累计运行任务数", str(summary.total_runs))
    table.add_row("成功交付数（首次通过 / 自愈通过）", f"{summary.completed_runs} ({summary.first_pass_runs} / {summary.self_healed_runs})")
    table.add_row("最终交付成功率", f"{summary.success_rate}%")
    table.add_row("首次零重试通过率", f"{summary.first_pass_rate}%")
    table.add_row("平均耗时", f"{summary.avg_duration_ms} ms")
    table.add_row("累计总 Token", str(summary.total_tokens))
    table.add_row("累计估算成本", f"${summary.total_estimated_cost_usd:.6f}")
    console.print(table)


if __name__ == "__main__":
    app()

