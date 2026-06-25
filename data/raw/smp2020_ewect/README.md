# SMP2020-EWECT 原始数据

官方页面：https://smp2020ewect.github.io/

本项目实际数据当前位于项目根目录 `评测数据集/`。为了避免复制约数万条数据，本目录只作为标准数据目录说明。

推荐结构：

```text
data/raw/smp2020_ewect/
├── train/
│   ├── usual_train.txt
│   └── virus_train.txt
└── eval/
    ├── usual_eval_labeled.txt
    └── virus_eval_labeled.txt
```

可直接使用根目录现有数据运行：

```bash
python -m src.smp_preprocess \
  --train 评测数据集/train/usual_train.txt 评测数据集/train/virus_train.txt \
  --valid 评测数据集/eval（刷榜数据集）/usual_eval_labeled.txt 评测数据集/eval（刷榜数据集）/virus_eval_labeled.txt \
  --output-dir data/processed/emotion_model_data
```
