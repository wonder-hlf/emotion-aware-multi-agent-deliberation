# 融合微博情绪识别与多Agent协同机制的虚拟圆桌议题讨论系统

本项目使用 SMP2020-EWECT 微博情绪分类数据集训练中文六分类情绪识别模型，并将模型接入多Agent虚拟圆桌系统，动态更新 Agent latent states 中的 emotion 维度。系统使用内置模板构建长期 persona，不声称从 SMP2020-EWECT 学习真实用户画像。

## 一、最终技术路线

```text
SMP2020-EWECT 通用微博 + 疫情微博
        ↓
文本清洗与标签统计
        ↓
MultinomialNB / LogisticRegression / LinearSVC 对比
        ↓
MacBERT-large Transformer 主情绪模型
        ↓
按严格验证集 Macro-F1 自动选择主情绪模型
        ↓
模板 Persona + 议题资料情绪 + 讨论历史
        ↓
动态生成 belief / goal / value / stance / emotion / communication
        ↓
多Agent多轮圆桌讨论
        ↓
每条发言情绪识别与 emotion state 更新
        ↓
情绪轨迹 + Debatrix式论证分析 + 最终讨论结论 + 结构化报告
```

## 二、为什么使用模板 Persona

SMP2020-EWECT 是微博情绪分类数据集，每条数据包含 `id`、`content` 和 `label`，但不包含稳定用户 ID 和长期用户历史。因此：

- SMP2020-EWECT 用于训练微博情绪识别模型。
- Agent 的长期 persona 来自系统内置角色模板。
- topic-specific latent states 由议题资料、persona、情绪识别结果和讨论历史动态生成。
- 本项目不把模板 Agent 描述为“由真实微博用户历史学习得到”。

## 三、数据集与标签

数据目录：[评测数据集](./评测数据集)

官方页面：https://smp2020ewect.github.io/

训练数据：

| 子集 | 数量 |
|---|---:|
| 通用微博训练集 | 27,768 |
| 疫情微博训练集 | 8,606 |
| 合计 | 36,372 |

情绪标签：

```text
neutral / happy / angry / sad / fear / surprise
```

## 四、情绪分类模型

运行训练：

```bash
python train/train_emotion_classifier.py --output-dir models/emotion_classifier
```

训练默认执行微博清洗、split 内去重，并从主验证/测试指标中排除与训练集重复的文本。严格主验证集结果：

| 模型 | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 |
|---|---:|---:|---:|---:|
| CountVectorizer + MultinomialNB | 0.6599 | 0.5977 | 0.5820 | 0.5809 |
| Char TF-IDF + LogisticRegression | 0.6983 | 0.6247 | **0.6502** | **0.6347** |
| Char TF-IDF + LinearSVC | **0.6992** | **0.6332** | 0.6322 | 0.6320 |

系统按严格主验证集 Macro-F1 自动选择最佳模型；当前选择字符级 TF-IDF `(2,4)` + LogisticRegression。最终测试集结果为：

| 测试口径 | 数量 | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| 严格主测试集：去重并排除训练重叠 | 7,237 | 0.7025 | 0.6537 |
| 完整清洗去重测试集 | 7,712 | 0.7159 | 0.6646 |

统一预处理数据：

```bash
python -m src.smp_preprocess \
  --train 评测数据集/train/usual_train.txt 评测数据集/train/virus_train.txt \
  --valid 评测数据集/eval（刷榜数据集）/usual_eval_labeled.txt 评测数据集/eval（刷榜数据集）/virus_eval_labeled.txt \
  --output-dir data/processed/emotion_model_data
```

输出文件：

```text
models/emotion_classifier/
├── vectorizer.pkl
├── classifier.pkl
├── tfidf_vectorizer.pkl
├── linear_svc.pkl
├── logistic_regression.pkl
├── label2id.json
├── metrics.json
└── README.md
```

## 五、系统功能

- 选择内置测试议题或输入自定义议题
- 导入 PDF、Word、网页与文本资料
- 使用模板 Persona 创建 2 至 6 个 Agent
- 生成六维 topic-specific latent states
- 使用 DeepSeek API 或本地模板生成多轮发言
- 每次发言后调用 SMP2020-EWECT 情绪模型更新 emotion state
- 支持用户追问和指定 Agent 回应
- 展示 Agent 逐轮情绪变化、语义相似度热力图和雷达评分
- 抽取 claim、reason、evidence、rebuttal
- 输出交锋关系、共识、分歧和 Markdown 报告
- 生成总结性最终言论、建议立场、实施条件、行动项与未决问题
- 将面向用户的工作台与 NLP 技术分析、模型实验分离展示
- 对比有无 SMP2020 情绪分类器的系统消融结果

## 六、目录结构

```text
.
├── app.py
├── 评测数据集/
├── data/
│   ├── demo_agents/manual_agents.json
│   └── cases.json
├── models/
│   └── emotion_classifier/
├── src/
│   ├── emotion_classifier.py
│   ├── transformer_emotion_classifier.py
│   ├── conclusion_generator.py
│   ├── state_extractor.py
│   ├── debate_agent.py
│   ├── debate_manager.py
│   ├── debate_analyzer.py
│   ├── evaluator.py
│   └── report_generator.py
├── train/
│   ├── train_emotion_classifier.py
│   └── train_transformer_emotion_classifier.py
├── tests/
└── outputs/
```

早期 Pchatbot 与旧版讨论模块已迁移到 `legacy/`，不属于当前主实验路线。

## 七、安装与运行

```powershell
py -3.11 -m venv nlp_finalProject
.\nlp_finalProject\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

完整训练、部署评测、消融和人工评测指令见：[docs/训练与评测指令.md](./docs/训练与评测指令.md)。

可选高级评价依赖：

```bash
pip install -r requirements-evaluation.txt
```

本机 Intel XPU 主路线 Transformer 情绪模型：

```powershell
.\train\setup_xpu_env.ps1
.\train\run_strongest_pipeline.ps1
```

Linux 可运行：

```bash
bash train/run_local_gpu_pipeline.sh
```

或手动运行：

```powershell
python -m pip install -r requirements-transformer.txt
python train/train_transformer_emotion_classifier.py `
  --model-name models/pretrained/chinese-macbert-large `
  --output-dir models/emotion_transformer `
  --device xpu --bf16 `
  --epochs 5 --batch-size 1 --eval-batch-size 1 --gradient-accumulation-steps 16
```

DeepSeek API 配置写入 `.env`：

```text
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_API_KEY=your-key
```

前端默认关闭 API 增强并优先加载本机 MacBERT-large 情绪模型，因此无需远程服务即可运行。Transformer尚未训练时会明确回退到轻量本地模型。

## 开源说明

本仓库不提交 `.env`、本地日志、Python 缓存、Transformer checkpoint 和预训练大模型权重。轻量传统机器学习情绪分类模型保留在 `models/emotion_classifier/`，可直接用于默认本地演示；如需复现实验中的 Transformer 路线，请按上方训练指令下载预训练模型并重新生成 `models/emotion_transformer/` 下的大权重文件。

## 八、测试

```bash
python -m pytest -q
```

运行 emotion 模块消融实验：

```bash
python -m src.experiment_runner --mode emotion --output outputs/experiments/emotion_ablation.json
```

运行完整系统消融与部署策略评测：

```bash
python -m src.experiment_runner --mode system --output outputs/experiments/system_ablation.json
python train/evaluate_emotion_classifier.py --model-dir models/emotion_classifier
```

每个消融条件都会重新生成整场讨论，而不是事后删除字段。

测试覆盖：

- 文本清洗与数据聚合
- 相关文本检索
- 六维 latent states
- 已训练情绪模型推理
- 多Agent辩论与情绪轨迹
- 报告生成和终态检查

## 九、核心创新点

1. 将真实训练的中文微博六分类情绪模型接入多Agent状态更新，而不是只依赖 LLM 猜测情绪。
2. 将长期模板 persona 与 topic-specific latent states 分离，避免把临时情绪误当作长期人格。
3. 每条发言后动态更新 emotion state，形成可分析的多轮情绪轨迹。
4. 将情绪状态变化与 Debatrix 式论证结构、交锋关系和多维评分结合。
5. 使用规则可靠兜底、LLM 可选增强的结论生成器，输出可追溯的最终总结与行动建议。

## 十、局限性

- SMP2020-EWECT 不包含用户历史，不能用于学习真实用户 persona。
- LogisticRegression 使用 `predict_proba`；LinearSVC 使用 decision score softmax，后者不是严格校准概率。
- 模板 Persona 具有可控性和可解释性，但仍不代表真实用户。
- 当前情绪模型面向微博短文本，面对长篇正式文本时可能存在领域偏移。
- 整段预测在最终测试集上优于分句增强，因此默认使用整段预测；Agent长发言可显式使用分句增强保留情绪证据句。
- 可使用 `python -m src.manual_evaluation --log <日志.json> --output <标注.jsonl>` 建立人工评测集。
