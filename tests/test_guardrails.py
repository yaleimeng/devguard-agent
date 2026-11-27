"""沙箱安全护栏与确定性工具测试集。"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from src.mcp_server.guardrails import SecurityViolationError, WorkspaceGuard


@pytest.fixture()
def temp_guard(tmp_path: Path) -> WorkspaceGuard:
    """为每个测试用例创建独立隔离的临时沙箱目录。"""
    src_repo = Path(__file__).resolve().parent.parent / "sandbox_repo"
    ws = tmp_path / "sandbox_repo"
    shutil.copytree(
        src_repo,
        ws,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc"),
    )
    guard = WorkspaceGuard(workspace_root=ws)
    guard.baseline_dir = tmp_path / ".baseline"
    shutil.copytree(ws, guard.baseline_dir)
    return guard


def test_path_traversal_and_sensitive_files_blocked(temp_guard: WorkspaceGuard) -> None:
    """越界路径、绝对路径与敏感配置文件必须被安全边界严格拦截。"""
    for bad_path in ["../pyproject.toml", "../../Windows/System32", ".env", ".git/config"]:
        with pytest.raises(SecurityViolationError):
            temp_guard.resolve_safe_path(bad_path)

    with pytest.raises(SecurityViolationError):
        temp_guard.resolve_safe_path(str(Path(__file__).resolve()))


def test_python_ast_syntax_guard_prevents_corrupted_write(temp_guard: WorkspaceGuard) -> None:
    """写入存在语法错误的 Python 代码时应在落盘前被 AST 校验拦截。"""
    original = temp_guard.read_file_lines("pricing/models.py")
    with pytest.raises(ValueError, match="语法校验失败"):
        temp_guard.write_file("pricing/models.py", "def broken_func(:\n    pass\n")
    assert temp_guard.read_file_lines("pricing/models.py") == original


def test_run_pytest_and_diff_and_reset(temp_guard: WorkspaceGuard) -> None:
    """沙箱 pytest、Unified Diff 与一键重置应完整闭环。"""
    baseline_report = temp_guard.run_pytest("tests")
    assert baseline_report.passed is True
    assert baseline_report.total_tests >= 4

    temp_guard.edit_file_snippet(
        "pricing/discount_engine.py",
        'TWO_PLACES = Decimal("0.01")',
        'TWO_PLACES = Decimal("0.01")  # audited',
    )
    diff = temp_guard.get_diff()
    assert "pricing/discount_engine.py" in diff
    assert "+TWO_PLACES = Decimal(\"0.01\")  # audited" in diff

    temp_guard.reset_workspace()
    assert temp_guard.get_diff() == ""

