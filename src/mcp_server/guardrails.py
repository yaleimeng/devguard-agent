"""沙箱工作区安全执行边界与确定性工具封装。

核心安全原则（Security Guardrails）：
1. 路径白名单拦截：禁止越界读写（Path Traversal）与敏感目录修改（.git / .env / .venv）；
2. 确定性语法前置校验：写入 .py 文件前强制 ast.parse，低级语法错误不落盘；
3. 命令白名单与超时控制：禁止执行任意 Shell，仅允许受限 pytest 子进程且带强超时；
4. 上下文体积管控：文件读取与测试输出统一按上限截断，防止撑爆大模型上下文窗口。
"""

from __future__ import annotations

import ast
import difflib
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from src.config import PROJECT_ROOT, Settings, get_settings
from src.schemas import VerificationReport

FORBIDDEN_PARTS = {".git", ".env", ".venv", "venv", "__pycache__", ".pytest_cache"}


class SecurityViolationError(PermissionError):
    """当智能体试图突破安全执行边界时抛出的异常。"""


class WorkspaceGuard:
    """面向沙箱仓库的受控文件、Git Diff 与测试执行管理器。"""

    def __init__(self, workspace_root: Path | None = None, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.workspace_root = (workspace_root or self.settings.workspace_dir).resolve()
        self.baseline_dir = (PROJECT_ROOT / "data" / ".sandbox_baseline").resolve()
        self._ensure_baseline_snapshot()

    def _ensure_baseline_snapshot(self) -> None:
        """首次启动时自动备份干净的沙箱基线，支持脱离 Git 环境也能一键重置与 Diff。"""
        if not self.workspace_root.exists():
            return
        if not self.baseline_dir.exists():
            self.baseline_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(
                self.workspace_root,
                self.baseline_dir,
                ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc"),
            )

    def resolve_safe_path(self, rel_path: str) -> Path:
        """校验并解析目标相对路径，严格禁止目录穿越与受保护路径访问。"""
        if not rel_path or not rel_path.strip():
            raise SecurityViolationError("路径不能为空")

        normalized = rel_path.strip().replace("\\", "/")
        candidate_raw = Path(normalized)
        if candidate_raw.is_absolute():
            raise SecurityViolationError(f"安全拦截：禁止传入绝对路径 '{rel_path}'")

        resolved = (self.workspace_root / candidate_raw).resolve()
        if not resolved.is_relative_to(self.workspace_root):
            raise SecurityViolationError(
                f"安全拦截：路径 '{rel_path}' 越界，超出受限工作区 {self.workspace_root.name}"
            )

        rel_parts = resolved.relative_to(self.workspace_root).parts
        for part in rel_parts:
            if part in FORBIDDEN_PARTS or part.startswith(".env"):
                raise SecurityViolationError(f"安全拦截：禁止访问受保护路径 '{rel_path}'")

        return resolved

    def list_files(self) -> list[str]:
        """列出沙箱工作区内所有允许访问的文件（相对路径，POSIX 风格）。"""
        files: list[str] = []
        if not self.workspace_root.exists():
            return files
        for path in sorted(self.workspace_root.rglob("*")):
            if not path.is_file():
                continue
            rel_parts = path.relative_to(self.workspace_root).parts
            if any(part in FORBIDDEN_PARTS or part.startswith(".") for part in rel_parts):
                continue
            files.append(path.relative_to(self.workspace_root).as_posix())
        return files

    def read_file_lines(
        self, rel_path: str, start_line: int = 1, end_line: int | None = None
    ) -> str:
        """按行号范围读取文件内容，附带行号前缀并执行最大字符数截断。"""
        target = self.resolve_safe_path(rel_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"文件不存在：{rel_path}")

        lines = target.read_text(encoding="utf-8").splitlines()
        total = len(lines)
        start = max(1, start_line)
        end = min(total, end_line) if end_line is not None else total

        rendered = [f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1)]
        content = "\n".join(rendered)
        header = f"--- {rel_path} (第 {start}-{end} 行，共 {total} 行) ---\n"
        result = header + content
        max_chars = self.settings.max_file_read_chars
        if len(result) > max_chars:
            result = result[:max_chars] + f"\n... [内容已截断，上限 {max_chars} 字符]"
        return result

    def _validate_python_syntax(self, rel_path: str, content: str) -> None:
        """若为 Python 文件，落盘前强制进行 AST 语法校验。"""
        if rel_path.endswith(".py"):
            try:
                ast.parse(content, filename=rel_path)
            except SyntaxError as exc:
                raise ValueError(
                    f"Python 语法校验失败（{rel_path} 第 {exc.lineno} 行）：{exc.msg}"
                ) from exc

    def write_file(self, rel_path: str, content: str) -> str:
        """安全写入完整文件内容（自动校验 Python 语法并创建父目录）。"""
        target = self.resolve_safe_path(rel_path)
        self._validate_python_syntax(rel_path, content)
        target.parent.mkdir(parents=True, exist_ok=True)
        normalized_content = content.replace("\r\n", "\n")
        target.write_text(normalized_content, encoding="utf-8")
        line_count = len(normalized_content.splitlines())
        return f"已成功写入 {rel_path}（共 {line_count} 行，AST 语法校验通过）"

    def edit_file_snippet(self, rel_path: str, target_snippet: str, replacement: str) -> str:
        """精确片段替换（要求目标片段在文件中唯一匹配，避免误改）。"""
        target = self.resolve_safe_path(rel_path)
        if not target.exists():
            raise FileNotFoundError(f"文件不存在，无法片段替换：{rel_path}")

        original = target.read_text(encoding="utf-8").replace("\r\n", "\n")
        snippet = target_snippet.replace("\r\n", "\n")
        repl = replacement.replace("\r\n", "\n")

        occurrences = original.count(snippet)
        if occurrences == 0:
            raise ValueError(f"在 {rel_path} 中未找到完全匹配的目标代码片段，请先读取最新文件行号再修改")
        if occurrences > 1:
            raise ValueError(f"在 {rel_path} 中匹配到 {occurrences} 处相同片段，请补充更多上下文确保唯一匹配")

        updated = original.replace(snippet, repl, 1)
        self._validate_python_syntax(rel_path, updated)
        target.write_text(updated, encoding="utf-8")
        return f"已成功精确更新 {rel_path}（AST 语法校验通过）"

    def run_pytest(self, target_path: str = "tests") -> VerificationReport:
        """在受限工作区以白名单命令运行 pytest 单元测试并返回结构化验证报告。"""
        safe_target = self.resolve_safe_path(target_path)
        if not safe_target.exists():
            return VerificationReport(
                passed=False,
                exit_code=2,
                command=f"pytest -v --tb=short {target_path}",
                output_excerpt=f"测试目标路径不存在：{target_path}",
            )

        cmd = [sys.executable, "-m", "pytest", "-v", "--tb=short", str(safe_target)]
        started = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                check=False,
                cwd=str(self.workspace_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.settings.pytest_timeout_sec,
                env={
                    **{
                        k: v
                        for k, v in __import__("os").environ.items()
                        if k.upper() in {"PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE"}
                    },
                    "PYTHONUTF8": "1",
                    "PYTHONPATH": str(self.workspace_root),
                },
            )
            duration_ms = int((time.perf_counter() - started) * 1000)
            combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            exit_code = proc.returncode
        except subprocess.TimeoutExpired as exc:
            duration_ms = int((time.perf_counter() - started) * 1000)
            return VerificationReport(
                passed=False,
                exit_code=124,
                command=f"pytest -v --tb=short {target_path}",
                duration_ms=duration_ms,
                output_excerpt=(
                    f"安全超时拦截：pytest 执行超过 {self.settings.pytest_timeout_sec} 秒被强制终止。\n"
                    f"{str(exc.stdout or '')[:1000]}"
                ),
            )

        passed_match = re.search(r"(\d+)\s+passed", combined)
        failed_match = re.search(r"(\d+)\s+failed", combined)
        error_match = re.search(r"(\d+)\s+error", combined)
        passed_cnt = int(passed_match.group(1)) if passed_match else 0
        failed_cnt = (int(failed_match.group(1)) if failed_match else 0) + (
            int(error_match.group(1)) if error_match else 0
        )
        total_cnt = passed_cnt + failed_cnt

        max_chars = self.settings.max_test_output_chars
        excerpt = combined[-max_chars:] if len(combined) > max_chars else combined

        return VerificationReport(
            passed=(exit_code == 0 and total_cnt > 0),
            exit_code=exit_code,
            command=f"pytest -v --tb=short {target_path}",
            total_tests=total_cnt,
            passed_tests=passed_cnt,
            failed_tests=failed_cnt,
            duration_ms=duration_ms,
            output_excerpt=excerpt,
        )

    def get_diff(self) -> str:
        """生成当前沙箱工作区与基线快照的标准 Unified Diff。"""
        if not self.baseline_dir.exists():
            return ""

        baseline_files = {
            p.relative_to(self.baseline_dir).as_posix(): p
            for p in sorted(self.baseline_dir.rglob("*"))
            if p.is_file() and not any(part in FORBIDDEN_PARTS for part in p.parts)
        }
        current_files = {
            rel: self.workspace_root / rel for rel in self.list_files()
        }

        all_paths = sorted(set(baseline_files.keys()) | set(current_files.keys()))
        diff_chunks: list[str] = []

        for rel in all_paths:
            old_lines = (
                baseline_files[rel].read_text(encoding="utf-8").splitlines(keepends=True)
                if rel in baseline_files
                else []
            )
            new_lines = (
                current_files[rel].read_text(encoding="utf-8").splitlines(keepends=True)
                if rel in current_files
                else []
            )
            if old_lines == new_lines:
                continue
            chunk = "".join(
                difflib.unified_diff(
                    old_lines,
                    new_lines,
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                )
            )
            if chunk:
                diff_chunks.append(chunk)

        return "\n".join(diff_chunks).strip()

    def reset_workspace(self) -> str:
        """将沙箱工作区一键还原至初始基线状态，便于反复演示与评测。"""
        if not self.baseline_dir.exists():
            raise RuntimeError("未找到沙箱基线快照，无法执行重置")

        for item in list(self.workspace_root.iterdir()):
            if item.name in {".git"}:
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()

        for src in self.baseline_dir.rglob("*"):
            rel = src.relative_to(self.baseline_dir)
            dst = self.workspace_root / rel
            if src.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

        return f"沙箱仓库 {self.workspace_root.name} 已重置为干净基线状态。"
