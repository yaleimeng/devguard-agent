# 企业订单计费与折扣规则引擎（演示靶场）

本目录是 **DevGuard-Agent** 操作的受限业务代码仓库，用于在可控沙箱中演示：
- **需求分析与任务拆解**（Planner）
- **人工架构审批与意见打回修订**（LangGraph `interrupt()` + Checkpointer）
- **通过 MCP 工具安全修改代码与运行单元测试**（Coder + Verifier）
- **测试失败自动根因诊断与自愈闭环**（Diagnoser → Coder）

目录结构：
- `pricing/models.py`：订单与结算结果数据模型
- `pricing/discount_engine.py`：折扣与件均价计算核心引擎
- `tests/test_discount_engine.py`：Pytest 单元测试集

