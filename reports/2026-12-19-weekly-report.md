# LLMOps Weekly — 2026-12-19

**主题：从 Agent Skill 的规模化采用，走向共享业务上下文与可验证执行轨迹。**

研究窗口：2026-12-13 至 2026-12-19。本文优先采用厂商官方工程文章、产品公告和项目文档；对产品能力的描述不等于推荐直接引入。

## 1. 本周值得关注的变化

### 1.1 Uber：Skill 已成为企业级工作流资产

2026-11-23，Uber 工程团队披露其 Agent Skills Marketplace 已超过 5,000 个 Skill，单月调用超过 100 万次。其治理方式分为 Domain、Core、Always-on 三层：领域团队可在同伴 Review 与 CI 通过后发布；高复用 Skill 再晋级到平台团队维护的 Core；少量通用 Skill 默认启用。统一 CLI 负责把相同 Skill 分发到 Claude Code、Codex、OpenCode 等不同 Agent，并把使用反馈回流给负责人。

启示：Skill 数量不是成熟度指标。真正重要的是所有权、分级晋升、CI 质量门禁、跨 Harness 分发和调用反馈。

来源：https://www.uber.com/us/en/blog/optimizing-ubers-agent-skills/

### 1.2 Langfuse：评测对象从单次 Observation 扩展到整条 Trace

2026-12-04，Langfuse 发布 Trace-level Evaluations Beta。评测器可以读取 Trace messages，覆盖系统提示、用户输入、工具调用及结果、最终回答；支持 LLM-as-a-Judge、Decision Model 和 Code Evaluator。这样可以评估是否完成任务、是否执行必要工具步骤、工具调用次数以及最终结果类别。

2026-12-10，Trace Evaluation Rules 进一步支持 Public API 与 MCP 创建和管理，可把 `target: trace` 的规则纳入部署流水线、版本控制并跨项目复制。注意该能力仍为 Beta，且要求兼容的 v4 events ingestion / SDK。

来源：
- https://langfuse.com/changelog/2026-12-04-trace-evaluations-beta
- https://langfuse.com/changelog/2026-12-10-trace-evaluations-api-mcp

### 1.3 Databricks：企业上下文层开始独立于单个 Agent

2026-12-16，Databricks 发布 Unity Ontology：一个开放、受治理的企业上下文层，位于 Unity Catalog 体系内，通过 MCP 与 API 供不同厂商的 Agent 使用。公告强调上下文与数据沿用同一套权限治理、知识来源可追溯、领域专家负责审核，并支持通过 Ontology Management API 以代码方式管理上下文。其初始开源实现作为 Unity Catalog OSS 的一部分发布。

启示：企业知识不应散落在各个 Agent 的提示词、私有记忆和 MCP Server 中；业务术语、规则、来源、权限和责任人需要成为共享且可治理的资产。对 EDA 场景，这更适合借鉴其治理模式，而不是直接假设 Databricks 是现有平台的必需依赖。

来源：
- https://www.databricks.com/company/newsroom/press-releases/databricks-introduces-unity-ontology-open-governed-context-every
- https://www.databricks.com/blog/introducing-unity-ontology-open-governed-context-layer-enterprise-ai

### 1.4 MCP 与 Agent Skills 的标准化方向

Google Open Source Blog 于 2026-11-11 介绍 Agent Skills 规范与 MCP 一同进入 Linux Foundation Agentic AI Foundation 的生态治理。MCP 解决 Agent 到实时工具/数据的连接，Skills 提供按需加载的程序性领域知识。两者互补，但仍需企业自己的身份、权限、审计和质量门禁。

来源：https://opensource.googleblog.com/2026/11/scaling-ai-agents-with-open-standards-mcp-aaif.html

## 2. 本周判断

趋势可归纳为三条：

1. **Skill Marketplace → Skill Lifecycle**：从写一个 `SKILL.md`，升级为分级、Owner、Review、CI、发布、回滚和使用反馈。
2. **Answer Eval → Trace Eval**：不只看答案，还要检查工具调用顺序、证据来源、失败恢复与禁止动作。
3. **Agent-local Context → Governed Shared Context**：跨 Agent 复用业务定义，并让每条上下文关联来源、权限和责任人。

对企业 DevOps 来说，最有价值的不是追逐新的 Agent 框架，而是把上述三条收敛成一套可测试的工程流程。

## 3. 代码实践：Agent Trace Quality Gate

本周在 `code/agent_trace_quality_gate.py` 实现一个标准库级的确定性验证器。它对规范化 Trace 检查：

- 事件 ID 是否存在且唯一；
- 工具调用是否在 allowlist，是否触发禁止操作；
- Tool Call 与 Tool Result 是否配对；
- Evidence 是否绑定预期 Source SHA 且有来源引用；
- Final 是否在证据之后出现，且之后没有额外事件。

```python
from agent_trace_quality_gate import evaluate_trace

result = evaluate_trace(
    events=trace_events,
    expected_sha=current_source_sha,
    allowed_tools={"read_file", "search_logs", "get_build_status"},
)

if result.status == "BLOCK":
    reject_automation(result.reasons)
elif result.status == "REVIEW":
    route_to_human_review(result.reasons)
else:
    publish_diagnosis()
```

这段代码只做离线决策，不负责认证 Trace 来源、执行 IAM、拦截真实工具调用，也不证明诊断语义正确。生产系统必须在工具执行层实施权限控制，并从可信采集链路生成事件。

测试覆盖 10 个场景：正常轨迹、缺少输入、过期 SHA、禁止工具、未授权工具、孤立结果、缺少来源引用、未完成工具调用、重复事件 ID、Final 后仍有事件。执行结果：**10/10 passed**。

## 4. 对 EDA DevOps 的落地建议

结合 Central Build、Jenkins、ELK、Kubernetes、Precheck 和 Backporting Platform，建议把“诊断 Agent”拆成三个可独立验收的层次：

```text
Jenkins / Central Build / ELK / Jira
                |
                v
      Evidence Adapter (read-only)
                |
                v
       Agent Diagnosis / Skill
                |
                v
       Trace Quality Gate
          /           \\
       BLOCK         REVIEW/PASS
         |               |
   stop action      human / report
                         |
                         v
              Eval Dataset + Feedback
```

优先建立统一的 Evidence Contract：`repo`、`source_sha`、`build_id`、`train_set_id`、`architecture`、`stage`、`log_ref`、`timestamp`。不要把完整内部日志或凭据放进公开仓库；对外只保留合成样本。

### 建议的 2 周 PoC

- 第 1–2 天：选 20 个脱敏 Central Build / Precheck 历史案例，定义预期结论和证据引用。
- 第 3–4 天：把 `central-build-analysis`、`precheck-diagnosis` 两个 Skill 绑定到同一 Evidence Contract。
- 第 5–7 天：采集规范化 Trace，运行确定性 Gate；LLM Judge 只评估语义质量，不替代 SHA / 权限 / 顺序检查。
- 第 8–10 天：比较 Claude Code、Codex 或 Lingma 在同一数据集上的结果；记录准确率、证据覆盖率、危险动作拦截、诊断耗时和单位正确诊断成本。

首轮只做离线回放或 Shadow Mode，不开放自动 Merge、Push 或 Deploy。

## 5. 个性化建议

你当前最有复利的路线不是再搭一套通用 Agent 平台，而是把现有 Central Build 与 Jenkins Diagnosis 的真实工程知识产品化：

1. **把 Skill 当作可发布的软件包**：每个 Skill 明确 Owner、适用范围、输入输出契约、依赖工具、版本和回归样本；采用 Domain → Core → Default 的晋级机制。
2. **把证据关联做成平台基础能力**：`TrainSet → buildKey → repo/source SHA → log_ref → trace_id → evaluator_version` 应可追溯。尤其防止 Jenkins SUCCESS 与当前 PR SHA 不一致时仍被当作有效证据。
3. **用真实工程指标证明 AI 价值**：优先跟踪正确诊断率、证据完整率、无效重跑减少量、研发等待时间、人工复核耗时和每次正确诊断成本。Agent 调用次数只能作为采用率指标。
4. **把 Backporting Platform 作为 Skill Engineering 试点**：它有明确输入、业务规则、冲突场景和可验证结果，适合做跨 Agent 配对评测；不要一开始就覆盖所有 DevOps 领域。
5. **控制项目数量**：本阶段把一个真实流程跑通，比同时建设知识图谱、Agent Marketplace、RAG 平台和多 Agent 编排更容易形成可展示成果。

职业定位上，这条路径能把你从 CI/CD 自动化执行者，推向理解 EDA 研发交付、能设计 Agent 运行约束和评测体系的 Platform Engineer。它也沉淀了可迁移资产：Evidence Contract、Skills、Eval Dataset、Policy Gate 和交付指标。

## 6. Sources

- Uber Engineering, 2026-11-23: https://www.uber.com/us/en/blog/optimizing-ubers-agent-skills/
- Langfuse, 2026-12-04: https://langfuse.com/changelog/2026-12-04-trace-evaluations-beta
- Langfuse, 2026-12-10: https://langfuse.com/changelog/2026-12-10-trace-evaluations-api-mcp
- Databricks, 2026-12-16: https://www.databricks.com/company/newsroom/press-releases/databricks-introduces-unity-ontology-open-governed-context-every
- Google Open Source Blog, 2026-11-11: https://opensource.googleblog.com/2026/11/scaling-ai-agents-with-open-standards-mcp-aaif.html
