"""全局配置管理模块。

基于 pydantic-settings 从环境变量与 .env 文件加载配置，
集中管控大模型端点、持久化存储驱动、安全执行边界及熔断参数。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """应用全局配置模型。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- 大模型 API 配置（OpenAI 兼容接口） ---
    llm_base_url: str = Field(
        default="http://192.168.1.100:8000/v1",
        description="大模型 OpenAI 兼容服务 Base URL（例如局域网 vLLM / Ollama 地址）",
    )
    llm_api_key: str = Field(
        default="EMPTY",
        description="大模型 API Key（本地局域网推理服务通常为 EMPTY）",
    )
    llm_model: str = Field(
        default="qwen3.8-27B",
        description="调用的模型名称",
    )
    llm_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="采样温度（编码与规划任务建议保持低温以增强确定性）",
    )
    llm_timeout_sec: int = Field(
        default=120,
        ge=10,
        description="单次大模型请求超时时间（秒）",
    )
    llm_structured_mode: Literal["auto", "function_calling", "json_mode"] = Field(
        default="auto",
        description="结构化输出兼容模式，auto 会自动在结构化调用与 JSON 提取间平滑降级",
    )
    llm_enable_thinking: bool = Field(
        default=False,
        description="是否开启模型深度思考模式（如 Qwen3 thinking）；默认关闭以降低延迟并避免结构化调用超时",
    )
    llm_input_cost_per_1m: float = Field(
        default=0.15,
        ge=0.0,
        description="输入 Token 估算单价（美元/百万 Token）",
    )
    llm_output_cost_per_1m: float = Field(
        default=0.60,
        ge=0.0,
        description="输出 Token 估算单价（美元/百万 Token）",
    )
    mock_mode: bool = Field(
        default=False,
        description="是否开启离线演练 Mock 模式（无需连接大模型即可走通全部状态机）",
    )

    # --- LangGraph 持久化配置 ---
    checkpoint_backend: Literal["sqlite", "postgres"] = Field(
        default="sqlite",
        description="LangGraph Checkpointer 后端类型",
    )
    sqlite_db_path: Path = Field(
        default=Path("data/checkpoints.db"),
        description="SQLite 持久化数据库路径",
    )
    postgres_dsn: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/devguard",
        description="PostgreSQL 持久化连接串",
    )

    # --- 工具传输与安全执行边界 ---
    tool_transport: Literal["mcp", "direct"] = Field(
        default="mcp",
        description="工具调用方式：mcp（独立 MCP Server 进程）或 direct（同进程直连）",
    )
    workspace_root: Path = Field(
        default=Path("sandbox_repo"),
        description="允许智能体操作的受限代码仓库根目录",
    )
    max_retries: int = Field(
        default=3,
        ge=1,
        le=10,
        description="测试失败后的最大自动修复重试次数（超过即熔断转人工）",
    )
    max_coder_steps: int = Field(
        default=12,
        ge=3,
        le=30,
        description="单轮编码节点允许的最大工具调用步数",
    )
    pytest_timeout_sec: int = Field(
        default=30,
        ge=5,
        le=180,
        description="沙箱 pytest 子进程执行超时时间（秒）",
    )
    max_file_read_chars: int = Field(
        default=16000,
        description="单次文件读取最大字符数（防上下文溢出）",
    )
    max_test_output_chars: int = Field(
        default=4000,
        description="测试输出最大保留字符数（防 Traceback 撑爆上下文）",
    )

    # --- FastAPI 与指标持久化 ---
    api_host: str = Field(default="0.0.0.0", description="FastAPI 监听地址")
    api_port: int = Field(default=8010, description="FastAPI 监听端口")
    metrics_db_path: Path = Field(
        default=Path("data/metrics.db"),
        description="运行日志、耗时与 Token 指标库路径",
    )

    def resolve_path(self, path: Path) -> Path:
        """将相对路径解析为基于项目根目录的绝对路径。"""
        if path.is_absolute():
            return path
        return (PROJECT_ROOT / path).resolve()

    @property
    def workspace_dir(self) -> Path:
        """解析后的沙箱工作区绝对路径。"""
        return self.resolve_path(self.workspace_root)

    @property
    def sqlite_path(self) -> Path:
        """解析后的 SQLite Checkpointer 数据库路径。"""
        path = self.resolve_path(self.sqlite_db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def metrics_path(self) -> Path:
        """解析后的指标 SQLite 数据库路径。"""
        path = self.resolve_path(self.metrics_db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """获取缓存的全局配置单例。"""
    return Settings()

