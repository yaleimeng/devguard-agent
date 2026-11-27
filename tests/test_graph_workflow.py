"""LangGraph 状态机、SqliteSaver 持久化中断恢复、MCP 协议与 FastAPI 集成测试。"""

from __future__ import annotations

import shutil
from pathlib import Path

import httpx
import pytest

from src.api.main import app
from src.config import Settings, get_settings
from src.graph.builder import DevGuardRunner
from src.graph.observability import MetricsStore
from src.graph.presets import PRESET_SCENARIOS
from src.mcp_server.tool_provider import load_coding_tools
from src.schemas import HumanDecision


@pytest.fixture()
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """构造独立隔离的测试环境（独立沙箱、独立 SQLite Checkpointer 与指标库，开启 Mock 模式）。"""
    src_repo = Path(__file__).resolve().parent.parent / "sandbox_repo"
    ws = tmp_path / "sandbox_repo"
    shutil.copytree(
        src_repo,
        ws,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc"),
    )

    cfg = Settings(
        mock_mode=True,
        checkpoint_backend="sqlite",
        sqlite_db_path=tmp_path / "checkpoints.db",
        metrics_db_path=tmp_path / "metrics.db",
        workspace_root=ws,
        tool_transport="direct",
        max_retries=3,
    )
    monkeypatch.setattr("src.config.get_settings", lambda: cfg)
    monkeypatch.setattr("src.graph.nodes.get_settings", lambda: cfg)
    monkeypatch.setattr("src.graph.builder.get_settings", lambda: cfg)
    monkeypatch.setattr("src.api.main.get_settings", lambda: cfg)
    get_settings.cache_clear()
    return cfg


@pytest.mark.asyncio
async def test_interrupt_revise_restart_approve_and_self_heal(isolated_settings: Settings) -> None:
    """验证完整核心链路：规划 → interrupt 挂起 → 人工打回修订 → 跨实例持久化恢复 → 批准 → 测试失败自愈 → 交付。"""
    runner1 = DevGuardRunner(
        settings=isolated_settings,
        workspace_root=isolated_settings.workspace_dir,
        metrics_store=MetricsStore(db_path=isolated_settings.metrics_path, settings=isolated_settings),
    )

    scenario_a = PRESET_SCENARIOS[0]
    # 1. 启动任务，到达 interrupt() 人工审批点挂起
    state1 = await runner1.start_task(requirement=scenario_a.requirement, thread_id="e2e-feature-01")
    assert state1.status == "waiting_approval"
    assert state1.plan is not None
    assert state1.pending_interrupt is not None
    assert state1.revision_count == 0

    # 2. 模拟人工打回并追加“封顶 40%”确定性约束
    state2 = await runner1.resume_task(
        "e2e-feature-01",
        HumanDecision(
            action="revise",
            comment=scenario_a.suggested_revise_comment,
            reviewer="Architect",
        ),
    )
    assert state2.status == "waiting_approval"
    assert state2.revision_count == 1
    assert state2.plan is not None
    assert "40%" in state2.plan.summary

    # 3. 新建全新的 DevGuardRunner 实例（模拟服务重启后直接从 SqliteSaver 恢复持久化状态）
    runner2 = DevGuardRunner(
        settings=isolated_settings,
        workspace_root=isolated_settings.workspace_dir,
        metrics_store=MetricsStore(db_path=isolated_settings.metrics_path, settings=isolated_settings),
    )
    reloaded = await runner2.get_task_status("e2e-feature-01")
    assert reloaded.status == "waiting_approval"
    assert reloaded.revision_count == 1

    # 4. 批准实施：Mock 第 0 轮故意漏写封顶标签触发真实 pytest 失败 -> Diagnoser 诊断 -> 第 1 轮自愈全绿通过
    final_state = await runner2.resume_task(
        "e2e-feature-01",
        HumanDecision(action="approve", comment="方案清晰，批准实施", reviewer="Architect"),
    )
    assert final_state.status == "completed"
    assert final_state.retry_count == 1
    assert final_state.verification is not None
    assert final_state.verification.passed is True
    assert final_state.diagnosis is not None
    assert 'MAX_DISCOUNT_CAP_RATE = Decimal("0.40")' in final_state.git_diff
    assert final_state.total_tokens > 0


@pytest.mark.asyncio
async def test_human_abort_flow(isolated_settings: Settings) -> None:
    """验证人工审批选择 abort 时立即安全终止，不修改沙箱代码。"""
    runner = DevGuardRunner(settings=isolated_settings)
    started = await runner.start_task(
        requirement=PRESET_SCENARIOS[1].requirement,
        thread_id="e2e-abort-01",
    )
    assert started.status == "waiting_approval"

    aborted = await runner.resume_task(
        "e2e-abort-01",
        HumanDecision(action="abort", comment="需求暂缓排期", reviewer="PM"),
    )
    assert aborted.status == "aborted"
    assert aborted.git_diff == ""


@pytest.mark.asyncio
async def test_fastapi_endpoints_end_to_end(isolated_settings: Settings) -> None:
    """验证 FastAPI 演示台、REST 创建/查询/审批恢复及可观测指标接口。"""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 静态单文件 HTML 审批台
        home = await client.get("/")
        assert home.status_code == 200
        assert "DevGuard-Agent" in home.text

        # 健康检查与预设场景
        health = await client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["mock_mode"] is True

        presets = await client.get("/api/v1/presets")
        assert presets.status_code == 200
        assert len(presets.json()) >= 2

        # 提交场景 B（线上缺陷修复）
        create_resp = await client.post(
            "/api/v1/tasks",
            json={
                "requirement": PRESET_SCENARIOS[1].requirement,
                "thread_id": "api-bugfix-01",
            },
        )
        assert create_resp.status_code == 200
        assert create_resp.json()["status"] == "waiting_approval"

        # 批准执行并走完自愈修复
        decide_resp = await client.post(
            "/api/v1/tasks/api-bugfix-01/decision",
            json={"action": "approve", "comment": "确认修复", "reviewer": "DotNet-Caller"},
        )
        assert decide_resp.status_code == 200
        data = decide_resp.json()
        assert data["status"] == "completed"
        assert data["verification"]["passed"] is True
        assert data["retry_count"] == 1

        # 指标看板应记录本次成功自愈任务
        metrics = await client.get("/api/v1/metrics/summary")
        assert metrics.status_code == 200
        m_json = metrics.json()
        assert m_json["completed_runs"] >= 1
        assert m_json["self_healed_runs"] >= 1


@pytest.mark.asyncio
async def test_mcp_stdio_protocol_tool_discovery(tmp_path: Path) -> None:
    """验证通过标准 MCP stdio 协议真实启动子进程并发现/调用沙箱工具。"""
    src_repo = Path(__file__).resolve().parent.parent / "sandbox_repo"
    ws = tmp_path / "sandbox_repo"
    shutil.copytree(
        src_repo,
        ws,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc"),
    )
    cfg = Settings(tool_transport="mcp", workspace_root=ws)

    async with load_coding_tools(workspace_root=ws, settings=cfg) as tools:
        tool_names = {t.name for t in tools}
        assert {
            "list_repo_files",
            "read_file_lines",
            "edit_file_snippet",
            "write_repo_file",
            "run_pytest_sandbox",
            "get_repo_diff",
        }.issubset(tool_names)

        list_tool = next(t for t in tools if t.name == "list_repo_files")
        output = await list_tool.ainvoke({})
        assert "pricing/discount_engine.py" in str(output)

