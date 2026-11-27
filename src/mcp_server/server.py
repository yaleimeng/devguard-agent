"""标准 MCP Server（基于官方 mcp FastMCP，stdio 传输协议）。

将沙箱代码仓库的文件检索、受控修改、Pytest 验证与 Git Diff 能力
封装为标准 Model Context Protocol (MCP) 工具，供 LangGraph 智能体通过
langchain-mcp-adapters 动态发现并调用。

运行方式：
    python -m src.mcp_server.server
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from src.mcp_server.guardrails import SecurityViolationError, WorkspaceGuard

mcp = FastMCP("devguard-repo-tools")


def _guard() -> WorkspaceGuard:
    override = os.environ.get("DEVGUARD_WORKSPACE_ROOT")
    if override:
        return WorkspaceGuard(workspace_root=Path(override))
    return WorkspaceGuard()


@mcp.tool()
def list_repo_files() -> str:
    """列出沙箱业务仓库中所有允许访问的相对文件路径。"""
    files = _guard().list_files()
    return json.dumps({"files": files, "count": len(files)}, ensure_ascii=False, indent=2)


@mcp.tool()
def read_file_lines(rel_path: str, start_line: int = 1, end_line: int = 200) -> str:
    """按行号范围读取沙箱仓库中的指定文件（带安全路径校验与字符截断）。"""
    try:
        return _guard().read_file_lines(rel_path, start_line=start_line, end_line=end_line)
    except (SecurityViolationError, FileNotFoundError, ValueError) as exc:
        return f"ERROR: {exc}"


@mcp.tool()
def edit_file_snippet(rel_path: str, target_snippet: str, replacement: str) -> str:
    """对沙箱仓库中的指定文件进行精确片段替换（写前自动执行 AST 语法校验）。"""
    try:
        return _guard().edit_file_snippet(rel_path, target_snippet, replacement)
    except (SecurityViolationError, FileNotFoundError, ValueError) as exc:
        return f"ERROR: {exc}"


@mcp.tool()
def write_repo_file(rel_path: str, content: str) -> str:
    """写入或新增沙箱仓库中的完整文件内容（写前自动执行 Python AST 语法校验）。"""
    try:
        return _guard().write_file(rel_path, content)
    except (SecurityViolationError, ValueError) as exc:
        return f"ERROR: {exc}"


@mcp.tool()
def run_pytest_sandbox(target_path: str = "tests") -> str:
    """在受限沙箱中执行 pytest 单元测试，返回 JSON 格式结构化验证报告。"""
    try:
        report = _guard().run_pytest(target_path=target_path)
        return report.model_dump_json(indent=2)
    except SecurityViolationError as exc:
        return json.dumps({"passed": False, "error": str(exc)}, ensure_ascii=False)


@mcp.tool()
def get_repo_diff() -> str:
    """获取当前沙箱仓库相对于干净基线的标准 Unified Diff。"""
    diff = _guard().get_diff()
    return diff or "(当前工作区无代码变更)"


if __name__ == "__main__":
    mcp.run(transport="stdio")

