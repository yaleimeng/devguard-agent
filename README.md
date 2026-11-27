# DevGuard-Agent

> 基于 **LangGraph（StateGraph + Checkpointer + `interrupt()`）**、**LangChain（LCEL + Pydantic 结构化契约 + Tool Calling）**、**标准 MCP Server** 与 **FastAPI** 构建的企业级可控研发智能体。

## 为什么做这个项目？

在实际企业研发落地中，简单的对话式代码生成脚本往往存在四大隐患：**需求未拆解直接盲写**、**缺少架构师审批卡点**、**测试报错后缺乏自愈与熔断机制**、**难以被现有业务平台（如 .NET / Java 工单系统）异步集成与统计成本**。

**DevGuard-Agent** 将大模型的泛化编码能力与确定性工程规则结合，以精炼、可复现的工程架构完整演示了生产级 Coding Agent 的核心闭环：

- **强结构化契约（LangChain LCEL + Pydantic V2）**：Planner 方案拆解与 Diagnoser 根因诊断均通过强 Schema 约束，并针对局域网私有化部署模型（如 `qwen3.8-27B` / vLLM / Ollama）内置多模式平滑降级解析。
- **持久化状态机与 Human-in-the-Loop（LangGraph）**：基于 `StateGraph` 编排多角色节点，使用 `AsyncSqliteSaver`（支持一行配置无缝切换 `AsyncPostgresSaver`）持久化执行快照；在 `approval_gate` 节点通过原生 `interrupt()` 挂起，支持**跨进程重启恢复**与 `approve`（批准）/ `revise`（附意见打回重规划）/ `abort`（终止）三种人工决策。
- **标准 MCP 工具协议 + 安全执行边界**：内置独立运行的标准 MCP Server（`src/mcp_server/server.py`），通过 `langchain-mcp-adapters` 动态加载工具；强制执行**路径白名单防目录穿越**、**Python 写入前 AST 语法预校验**、**命令白名单与 `pytest` 超时控制**、以及**上下文截断**。
- **沙箱验证与自愈熔断闭环**：代码写入后由确定性 `Verifier` 节点在隔离沙箱执行 `pytest`；若存在失败用例且未达 `max_retries` 上限，自动流转至 `Diagnoser` 提取 Traceback 根因并指导 `Coder` 自我修复，超过上限则触发确定性熔断并保留现场 Diff 转人工。
- **FastAPI 异步服务化 + 零构建单文件 HTML 审批台**：提供全中文 OpenAPI (`/docs`)、REST + SSE 流式进度推送接口（可直接对接现有 `.NET` / Web 平台），并内置零构建静态演示控制台与 SQLite 可观测指标面板（成功率、首次通过率、自愈率、耗时与 Token 账单）。

---

## 核心架构与状态机流转

```mermaid
flowchart TD
    Start(["FastAPI / CLI 提交任务 (thread_id)"]) --> Planner["Planner 节点\n仓库读取 + LCEL/Pydantic 方案拆解"]
    Planner --> Gate{"ApprovalGate 节点\nLangGraph interrupt() 持久化挂起"}

    Gate -- "revise + 修改意见\nCommand(resume)" --> Planner
    Gate -- "abort\nCommand(resume)" --> EndAbort(["结束: 人工终止"])
    Gate -- "approve\nCommand(resume)" --> Coder["Coder 节点\nMCP Tool Calling 受控改码"]

    Coder --> Verifier["Verifier 节点\n沙箱白名单 pytest 验证"]
    Verifier --> Cond{"验证结果判定"}

    Cond -- "全部通过" --> Reporter["Reporter 节点\n生成 PR 摘要 + Unified Diff + Token 账单"]
    Cond -- "失败 且 retries < max_retries" --> Diagnoser["Diagnoser 节点\n解析 Traceback 根因并生成修复指令"]
    Diagnoser --> Coder
    Cond -- "达到 max_retries 上限" --> Escalation["Escalation 节点\n熔断退出 + 保留现场转人工"]

    Reporter --> EndOK(["完成交付 (SQLite / PostgreSQL 持久化)"])
    Escalation --> EndFail(["熔断结束"])
```

---

## 快速开始

### 1. 安装依赖（推荐使用 `uv`）

```powershell
# 进入项目目录
cd devguard-agent

# 创建虚拟环境并安装核心与开发依赖
uv sync --extra dev

# 如需启用 PostgreSQL Checkpointer，请追加 postgres 可选依赖：
# uv sync --extra dev --extra postgres
```

### 2. 配置模型环境（默认适配局域网 `qwen3.8-27B`）

复制环境变量模板并按你的局域网推理服务地址修改：

```powershell
Copy-Item .env.example .env
```

编辑 `.env` 中的模型端点（支持 vLLM / Ollama / SGLang / DeepSeek / 通义千问等任意 OpenAI 兼容协议）：

```env
LLM_BASE_URL=http://<你的局域网IP>:<端口>/v1
LLM_API_KEY=EMPTY
LLM_MODEL=qwen3.8-27B
TOOL_TRANSPORT=mcp
CHECKPOINT_BACKEND=sqlite
MOCK_MODE=false
```

> **提示（断网/零模型演练模式）**：如果在演示现场暂时无法连通局域网大模型，只需设置 `MOCK_MODE=true`，即可零依赖完整演练 **真实 StateGraph + SqliteSaver 持久化 + `interrupt()` 人工打回修订 + 真实沙箱文件改写 + 真实 `pytest` 失败自愈全闭环**。

### 3. 启动 Web 审批演示台与 FastAPI 服务

```powershell
uv run devguard serve
```

启动后访问：
- **零构建单文件 HTML 审批演示台**：`http://127.0.0.1:8010/`
- **中文 Swagger / OpenAPI 接口文档**：`http://127.0.0.1:8010/docs`

### 4. 交互式 CLI 演练

```powershell
# 交互选择内置业务场景，在终端体验规划 -> 人工审批/打回 -> MCP 改码 -> 自愈 -> 彩色 Diff
uv run devguard run

# 查看某次持久化任务快照（即使重启终端也可恢复查看）
uv run devguard status <thread_id>

# 查看全局任务成功率、耗时与 Token 成本汇总
uv run devguard metrics

# 一键将沙箱业务仓库重置为干净基线
uv run devguard reset
```

---

## 内置业务演示靶场（`sandbox_repo/`）

为了避免“玩具 Demo”，项目内置了一个真实的微型**企业订单计费与折扣规则引擎**（采用 `Decimal` 财务精度），预置 2 个典型研发场景：

1. **场景 A（新需求开发）**：新增阶梯满减（满 200 减 20、满 500 减 60）+ 会员/优惠券叠加且总优惠封顶 50%。演示时可在审批卡点点击**“打回重规划”**并要求将封顶收紧为 **40%**，直观展示架构约束注入与状态机回环。
2. **场景 B（线上缺陷自愈）**：修复 `calculate_unit_average_price` 空订单除零崩溃，以及非法优惠券折扣率导致实付金额为负数的边界漏洞，并补充回归单测。

---

## 与现有 .NET / ASP.NET Core 业务平台集成示例

本服务将 Python LangGraph 能力封装为无状态 HTTP API + 持久化 Checkpointer，可由外部 `.NET` 工单系统或研发调度平台直接编排调用：

```csharp
using System.Net.Http.Json;

using var client = new HttpClient { BaseAddress = new Uri("http://127.0.0.1:8010") };

// 1. 提交研发任务（执行到 interrupt() 人工审批挂起点后返回待审方案）
var createRes = await client.PostAsJsonAsync("/api/v1/tasks", new
{
    requirement = "为订单折扣引擎新增阶梯满减与 50% 封顶规则并补充边界单测",
    reset_sandbox = true
});
var task = await createRes.Content.ReadFromJsonAsync<dynamic>();
string threadId = task.GetProperty("thread_id").GetString();

// 2. 技术负责人在 .NET 审批页面点击通过或打回后，调用恢复接口唤醒 LangGraph
var decisionRes = await client.PostAsJsonAsync($"/api/v1/tasks/{threadId}/decision", new
{
    action = "approve", // 可选: approve | revise | abort
    comment = "确认边界条件，批准实施",
    reviewer = "DotNet-TechLead"
});
```

---

## 测试与自动化评测

```powershell
# 运行全套单元测试（覆盖安全护栏、MCP stdio 协议发现、SqliteSaver 跨实例中断恢复与 FastAPI 集成）
uv run pytest -v

# 运行自动化评测基准（支持 MOCK_MODE=true 或真实局域网大模型）
uv run python evals/run_eval.py
```

---

## 安全执行边界设计

| 防护维度 | 确定性约束实现（`src/mcp_server/guardrails.py`） |
| :--- | :--- |
| **路径隔离** | 强制 `Path.resolve().is_relative_to(WORKSPACE_ROOT)`，拦截目录穿越（`..`）、绝对路径及 `.env`/`.git` 等敏感文件 |
| **语法守卫** | 写入任何 `.py` 文件前强制执行 `ast.parse()` 预校验，语法错误直接打回给 Agent 纠正而不污染工作区 |
| **受限执行** | 禁止任意 Shell 命令；仅允许白名单 `pytest` 子进程并在最小环境变量下执行，硬限制 `PYTEST_TIMEOUT_SEC=30` |
| **熔断与上下文控制** | 硬限制 `MAX_CODER_STEPS` 与 `MAX_RETRIES` 防止无限循环烧 Token；文件读取与 Traceback 输出按上限截断 |

---

## 目录结构

```text
devguard-agent/
├── src/
│   ├── config.py                  # Pydantic Settings 全局配置与安全边界参数
│   ├── schemas/models.py          # Pydantic V2 强类型业务契约与中文 OpenAPI DTO
│   ├── mcp_server/
│   │   ├── guardrails.py          # 路径白名单、AST 校验、沙箱 pytest 与 Diff/重置
│   │   ├── server.py              # 标准 MCP Server（FastMCP + stdio）
│   │   └── tool_provider.py       # MCP 协议客户端加载器 + 同进程回退适配器
│   ├── graph/
│   │   ├── state.py               # LangGraph AgentState 定义
│   │   ├── llm.py                 # ChatOpenAI 工厂 + 高鲁棒 LCEL 结构化输出
│   │   ├── nodes.py               # Planner / ApprovalGate / Coder / Verifier / Diagnoser / Reporter
│   │   ├── builder.py             # StateGraph 组装、SQLite/Postgres Checkpointer 与流式执行器
│   │   ├── observability.py       # SQLite 运行指标、耗时与 Token 成本追踪库
│   │   └── presets.py             # 内置一键演示企业场景
│   ├── api/
│   │   ├── main.py                # FastAPI 异步 REST / SSE 服务
│   │   └── static/index.html      # 零构建单文件 HTML 审批与 Diff 演示台
│   └── cli.py                     # Typer + Rich 交互式终端 CLI
├── sandbox_repo/                  # 内置业务靶场：企业订单折扣与结算规则引擎
├── evals/run_eval.py              # 自动化评测基准脚本
├── tests/                         # 护栏、状态机持久化恢复、MCP 协议与 API 集成测试
├── Dockerfile & docker-compose.yml
└── pyproject.toml
```

