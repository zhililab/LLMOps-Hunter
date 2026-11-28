# LLMOps 周报 | 2026-11-28
范围：11月23–28日。主题：从 Agent 可观测性走向知识与数据治理。

## 本周技术动态
- 11/24：Langfuse Topics 公测，聚类生产 trace，发现重复失败主题；聚类不是根因证明。
- 11/25：decision-model evaluator 可通过稳定 API 管理，适合评测配置版本化。
- 11/26：MCP 分发 skills，数值 metadata 过滤支持按耗时等条件选择样本。
- 11/26 v4.88.0：增加网关脱敏动作、组织级公共分享控制及 MCP 客户端能力记录；11/27 官方 changelog 发布网关 guardrails 说明。
来源：https://langfuse.com/changelog
https://github.com/langfuse/langfuse/releases/tag/v4.88.0
本周核实范围集中于 Langfuse，不代表全行业发布清单。

## 代码：结构化证据出口
```python
"""Fail-closed export of structured CI evidence; synthetic examples only."""
ALLOWED = {"result": {"SUCCESS", "FAILURE", "ABORTED"},
           "arch": {"x86", "arm"},
           "category": {"test", "infra", "unknown"}}

def export_evidence(event):
    """Drop free text and reject invalid or missing required fields."""
    if not isinstance(event, dict):
        raise ValueError("invalid event")
    output = {}
    for key, values in ALLOWED.items():
        value = event.get(key)
        if not isinstance(value, str) or value not in values:
            raise ValueError("invalid field: " + key)
        output[key] = value
    duration = event.get("duration_ms")
    if type(duration) is not int or not 0 <= duration <= 86400000:
        raise ValueError("invalid duration")
    output["duration_ms"] = duration
    return output

if __name__ == "__main__":
    sample = dict(result="FAILURE", arch="arm", category="test",
                  duration_ms=1200, raw_log="synthetic secret")
    assert "raw_log" not in export_evidence(sample)
    for key, value in [("result", "secret"), ("duration_ms", True),
                       ("category", None), ("arch", [])]:
        try:
            export_evidence(dict(sample, **{key: value}))
        except ValueError:
            continue
        raise AssertionError(key)
    print("5 checks passed")

```
只允许有限枚举和有界整数离开信任域；不发送原始日志、路径、源码或凭据。它不是通用 DLP，也不能替代网络隔离、授权和出口审计。自检代码已提供，本轮未执行 Python 测试。

## 个性化建议（脱敏）
结合 EDA 平台工程、团队 Claude Code 知识库、CI/CD、合入队列、日志分析与 backport 自动化，优先建立三层知识体系：Git 中版本化的通用 SOP/skills；内部只读检索的实时证据；独立的评测集与权限策略。不要把内部日志复制到公共知识库。先在本地做结构化提取，外部模型只收到批准字段；必要的原文留在内部受控模型或人工流程。技能应有 owner、版本、适用范围、验收用例与失效日期。
一周实验：选择20个脱敏历史失败样本（测试、基础设施、过期构建、未知各5），对比现有诊断与结构化输入诊断。记录正确率、拒答率、人工排查分钟、成本和敏感字段泄漏数。目标：泄漏为0，关键错误操作为0，正确率不低于基线，人工耗时下降20%作为探索目标而非承诺。先离线，再只读灰度，不开放自动合入。
二阶效应：知识库越大，过时知识和权限传播的成本越高。把知识当成有生命周期的工程资产，而不是文档堆积。2027 统一 CI/CD 的可迁移资产是证据契约、技能版本、评测集和权限模型，而非某个模型供应商。向上汇报用减少的研发等待和返工成本，不用 token 或调用次数。个人成长优先将这一脱敏实验沉淀为可公开复用的 AgentOps 工程案例，暂缓新增框架。
