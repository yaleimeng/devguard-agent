"""工具加载适配器：统一支持 MCP 协议调用与同进程直连调用。

默认通过 langchain-mcp-adapters 启动独立 MCP Server 子进程并动态发现工具；
当配置 TOOL_TRANSPORT=direct 或在受限测试环境中，可无缝降级为同进程安全工具，
保证核心编排代码与底层工具传输解耦。
"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from src.config import PROJECT_ROOT, Settings, get_settings
from src.mcp_server.guardrails import SecurityViolationError, WorkspaceGuard

logger = logging.getLogger(__name__)


def build_direct_tools(workspace_root: Path | None = None, settings: Settings | None = None) -> list[BaseTool]:
    """构建同进程直连版 LangChain 工具集（共用同一套 WorkspaceGuard 安全护栏）。"""
    guard = WorkspaceGuard(workspace_root=workspace_root, settings=settings)

    @tool
    def list_repo_files() -> str:
        """列出沙箱业务仓库中所有允许访问的相对文件路径。"""
        files = guard.list_files()
        return json.dumps({"files": files, "count": len(files)}, ensure_ascii=False, indent=2)

    @tool
    def read_file_lines(rel_path: str, start_line: int = 1, end_line: int = 200) -> str:
        """按行号范围读取沙箱仓库中的指定文件。"""
        try:
            return guard.read_file_lines(rel_path, start_line=start_line, end_line=end_line)
        except (SecurityViolationError, FileNotFoundError, ValueError) as exc:
            return f"ERROR: {exc}"

    @tool
    def edit_file_snippet(rel_path: str, target_snippet: str, replacement: str) -> str:
        """对沙箱仓库中的指定文件进行精确片段替换（写前自动执行 AST 语法校验）。"""
        try:
            return guard.edit_file_snippet(rel_path, target_snippet, replacement)
        except (SecurityViolationError, FileNotFoundError, ValueError) as exc:
            return f"ERROR: {exc}"

    @tool
    def write_repo_file(rel_path: str, content: str) -> str:
        """写入或新增沙箱仓库中的完整文件内容（写前自动执行 Python AST 语法校验）。"""
        try:
            return guard.write_file(rel_path, content)
        except (SecurityViolationError, ValueError) as exc:
            return f"ERROR: {exc}"

    @tool
    def run_pytest_sandbox(target_path: str = "tests") -> str:
        """在受限沙箱中执行 pytest 单元测试，返回 JSON 格式结构化验证报告。"""
        try:
            return guard.run_pytest(target_path=target_path).model_dump_json(indent=2)
        except SecurityViolationError as exc:
            return json.dumps({"passed": False, "error": str(exc)}, ensure_ascii=False)

    @tool
    def get_repo_diff() -> str:
        """获取当前沙箱仓库相对于干净基线的标准 Unified Diff。"""
        return guard.get_diff() or "(当前工作区无代码变更)"

    return [
        list_repo_files,
        read_file_lines,
        edit_file_snippet,
        write_repo_file,
        run_pytest_sandbox,
        get_repo_diff,
    ]


@asynccontextmanager
async def load_coding_tools(
    workspace_root: Path | None = None,
    settings: Settings | None = None,
) -> AsyncIterator[list[BaseTool]]:
    """异步上下文管理器：根据配置通过 MCP 协议或直连模式提供 LangChain 工具列表。"""
    cfg = settings or get_settings()
    resolved_ws = (workspace_root or cfg.workspace_dir).resolve()

    if cfg.tool_transport == "mcp":
        try:
            from langchain_mcp_adapters.client import MultiServerMCPClient

            env = dict(os.environ)
            env["PYTHONUTF8"] = "1"
            env["PYTHONPATH"] = str(PROJECT_ROOT)
            env["DEVGUARD_WORKSPACE_ROOT"] = str(resolved_ws)

            client = MultiServerMCPClient(
                {
                    "devguard-repo": {
                        "command": sys.executable,
                        "args": ["-m", "src.mcp_server.server"],
                        "transport": "stdio",
                        "env": env,
                    }
                }
            )
            tools = await client.get_tools()
            logger.info("已通过 MCP stdio 协议成功加载 %d 个沙箱工具", len(tools))
            yield tools
            return
        except Exception as exc:
            logger.warning("MCP 客户端加载失败，自动降级为同进程安全工具模式：%s", exc)

    yield build_direct_tools(workspace_root=resolved_ws, settings=cfg)
