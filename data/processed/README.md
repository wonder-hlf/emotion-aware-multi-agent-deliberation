# Processed 数据目录

当前主流程产物位于 `emotion_model_data/`：

```text
emotion_model_data/
├── smp_train.jsonl
├── smp_valid.jsonl
├── emotion_label_map.json
└── emotion_train_stats.json
```

这些文件由 `src.smp_preprocess` 从 SMP2020-EWECT 数据生成。

早期 Pchatbot 流程样例已迁移到项目根目录 `legacy/data/processed/`。
