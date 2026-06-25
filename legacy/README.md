# Legacy / Optional Extensions

本目录保存早期 Pchatbot 和旧版讨论分析实现，不属于当前主流程。

当前主流程只依赖：

```text
SMP2020-EWECT → 情绪分类模型 → 模板Persona → 动态状态 → 多Agent圆桌 → 情绪与论证分析
```

## legacy/src

- `preprocess.py`、`user_filter.py`、`agent_selector.py`：早期 Pchatbot 数据和用户筛选
- `discussion_engine.py`、`discussion_memory.py`：旧版讨论实现
- `chronological_analyzer.py`、`dimension_judges.py`、`checklist_evaluator.py`、`consensus_analyzer.py`：旧版分析实现

## legacy/data

保存早期 Pchatbot 脱敏样例和旧 demo agent 配置。

这些文件仅用于展示项目迭代过程。最终报告、PPT 和程序演示不应将其描述为当前主实验。
