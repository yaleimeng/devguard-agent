"""运行指标、耗时与 Token 成本持久化存储模块（SQLite）。

支持任务成功率、首次通过率、自愈后通过率、平均耗时及 Token 消耗分析，
可直接对接外部管理后台或用于自动化评测基准报表。
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from src.config import Settings, get_settings
from src.schemas import MetricsSummaryResponse, TaskRunRecord


class MetricsStore:
    """轻量级 SQLite 指标与审计日志仓库。"""

    def __init__(self, db_path: Path | None = None, settings: Settings | None = None):
        cfg = settings or get_settings()
        self.db_path = db_path or cfg.metrics_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_runs (
                    thread_id TEXT PRIMARY KEY,
                    requirement TEXT NOT NULL,
                    status TEXT NOT NULL,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    revision_count INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    total_duration_ms INTEGER NOT NULL DEFAULT 0,
                    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_run(
        self,
        *,
        thread_id: str,
        requirement: str,
        status: str,
        retry_count: int = 0,
        revision_count: int = 0,
        total_tokens: int = 0,
        total_duration_ms: int = 0,
        estimated_cost_usd: float = 0.0,
    ) -> None:
        """写入或更新单次智能体任务的聚合指标。"""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO task_runs (
                    thread_id, requirement, status, retry_count, revision_count,
                    total_tokens, total_duration_ms, estimated_cost_usd, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    requirement = excluded.requirement,
                    status = excluded.status,
                    retry_count = excluded.retry_count,
                    revision_count = excluded.revision_count,
                    total_tokens = excluded.total_tokens,
                    total_duration_ms = excluded.total_duration_ms,
                    estimated_cost_usd = excluded.estimated_cost_usd,
                    updated_at = excluded.updated_at
                """,
                (
                    thread_id,
                    requirement[:300],
                    status,
                    retry_count,
                    revision_count,
                    total_tokens,
                    total_duration_ms,
                    round(estimated_cost_usd, 6),
                    now,
                    now,
                ),
            )
            conn.commit()

    def get_summary(self, recent_limit: int = 15) -> MetricsSummaryResponse:
        """聚合计算任务成功率、首次通过率、耗时及成本统计。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM task_runs ORDER BY updated_at DESC"
            ).fetchall()

        total_runs = len(rows)
        completed_runs = sum(1 for r in rows if r["status"] == "completed")
        first_pass_runs = sum(
            1 for r in rows if r["status"] == "completed" and int(r["retry_count"]) == 0
        )
        self_healed_runs = sum(
            1 for r in rows if r["status"] == "completed" and int(r["retry_count"]) > 0
        )
        escalated_or_failed = sum(
            1 for r in rows if r["status"] in {"escalated", "failed"}
        )
        aborted_runs = sum(1 for r in rows if r["status"] == "aborted")

        finished_effective = completed_runs + escalated_or_failed
        success_rate = (
            round((completed_runs / finished_effective) * 100.0, 2)
            if finished_effective > 0
            else 0.0
        )
        first_pass_rate = (
            round((first_pass_runs / finished_effective) * 100.0, 2)
            if finished_effective > 0
            else 0.0
        )
        avg_duration = (
            round(sum(int(r["total_duration_ms"]) for r in rows) / total_runs, 1)
            if total_runs > 0
            else 0.0
        )
        total_tokens = sum(int(r["total_tokens"]) for r in rows)
        total_cost = round(sum(float(r["estimated_cost_usd"]) for r in rows), 6)

        recent = [
            TaskRunRecord(
                thread_id=r["thread_id"],
                requirement=r["requirement"],
                status=r["status"],
                retry_count=int(r["retry_count"]),
                revision_count=int(r["revision_count"]),
                total_tokens=int(r["total_tokens"]),
                total_duration_ms=int(r["total_duration_ms"]),
                estimated_cost_usd=float(r["estimated_cost_usd"]),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows[:recent_limit]
        ]

        return MetricsSummaryResponse(
            total_runs=total_runs,
            completed_runs=completed_runs,
            first_pass_runs=first_pass_runs,
            self_healed_runs=self_healed_runs,
            escalated_or_failed_runs=escalated_or_failed,
            aborted_runs=aborted_runs,
            success_rate=success_rate,
            first_pass_rate=first_pass_rate,
            avg_duration_ms=avg_duration,
            total_tokens=total_tokens,
            total_estimated_cost_usd=total_cost,
            recent_runs=recent,
        )
