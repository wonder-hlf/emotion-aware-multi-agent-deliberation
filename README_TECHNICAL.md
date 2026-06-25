# 技术说明：SMP2020-EWECT 情绪增强多Agent圆桌系统

## 1. 系统定位

当前主路线使用本机 Intel XPU 基于 SMP2020-EWECT 微调 MacBERT-large，不依赖 Slurm 或计算服务器，也不使用公开数据学习真实用户 persona。

```text
长期稳定状态：系统内置 Persona 模板
动态话题状态：belief / goal / value / stance / emotion / communication
真实监督主模型：MacBERT-large 微博六分类情绪识别，严格去重与污染控制
讨论生成：模板生成或 OpenAI-compatible API
讨论分析：时序论证抽取、交锋分析、共识分歧、多维评分
```

## 2. SMP2020-EWECT 数据读取

数据 TXT 文件为 JSON 数组：

```json
{"id": 1, "content": "微博文本", "label": "angry"}
```

训练脚本合并：

```text
清洗后训练数据 = 36,322 条
训练集去重与冲突处理后 = 34,402 条
主验证集去重并排除训练重叠后 = 3,570 条
主最终测试集去重并排除训练重叠后 = 7,237 条
```

标签映射：

```python
{
    "neutral": 0,
    "happy": 1,
    "angry": 2,
    "sad": 3,
    "fear": 4,
    "surprise": 5,
}
```

## 3. 轻量基线与强模型主线

### MultinomialNB

```text
字符级 CountVectorizer (2,3) → MultinomialNB(alpha=1.0)
```

体现朴素贝叶斯、词频特征、拉普拉斯平滑和 Macro-F1。

### LogisticRegression

```text
字符级 TF-IDF (2,4) → LogisticRegression
```

体现 TF-IDF、n-gram、线性分类器和类别权重。

### LinearSVC

```text
字符级 TF-IDF (2,4) → LinearSVC(C=1.0)
```

严格主验证集结果：

```text
LogisticRegression: Accuracy = 0.6983, Macro-F1 = 0.6347
LinearSVC: Accuracy = 0.6992, Macro-F1 = 0.6320
```

轻量基线按严格主验证集 Macro-F1 自动选择 LogisticRegression。主最终测试集结果为 Accuracy `0.7025`、Macro-F1 `0.6537`。

模型文件位于 `models/emotion_classifier/`。

效果优先主线使用`hfl/chinese-macbert-large`，通过镜像下载到项目内并在 Intel XPU 上启用类别加权损失、label smoothing、cosine调度、warmup、梯度检查点、BF16和early stopping。训练结果位于`models/emotion_transformer/`；未训练时系统透明回退到轻量模型。

## 4. 情绪推理接口

核心模块：[src/emotion_classifier.py](./src/emotion_classifier.py)

```python
classifier = EmotionClassifier("models/emotion_classifier")
prediction = classifier.predict(text)
```

返回：

```json
{
  "label": "angry",
  "label_zh": "愤怒/不满",
  "confidence": 0.72,
  "scores": {},
  "source": "SMP2020-EWECT LogisticRegression"
}
```

LogisticRegression 使用 `predict_proba`；LinearSVC 将 decision scores 经过 softmax 转换为可视化置信度。最终测试表明整段预测优于分句增强，因此通用接口默认整段预测；Agent多句长发言显式启用分句增强以保留最强情绪证据句。

## 5. 动态 Latent States

新议题开始时：

```text
模板 Persona
+ 议题
+ 资料摘要
+ 资料情绪分类结果（仅作为 source context，不覆盖 Agent emotion）
+ Persona 历史示例
→ 六维 topic-specific latent states
```

每条 Agent 发言后：

```text
Agent speech
→ SMP2020-EWECT 当前最佳情绪模型
→ emotion label + confidence
→ 更新 Agent belief / goal / stance / emotion / communication
→ 保存 emotion trajectory
```

因此，长期 Persona 与短期 emotion 被明确分离。

## 6. 多Agent调度

[src/debate_manager.py](./src/debate_manager.py) 将讨论分为：

```text
opening → rebuttal → synthesis
```

每轮每个 Agent 输出：

```text
content
stage
latent_states snapshot
emotion prediction
```

系统使用深拷贝保存每条发言当时的状态，避免后续 emotion 更新覆盖历史发言状态。

## 7. Debatrix式分析

[src/debate_analyzer.py](./src/debate_analyzer.py) 对每条发言抽取：

```text
claim / reason / evidence / rebuttal / stance / expression risks
```

优先使用显式 `reply_to`，并结合词项相似度构建跨 Agent 的：

```text
respond / support / rebut
```

评价维度：

```text
argument
source
language
clash
persona_consistency
state_consistency
```

共同关注与共识被分开：共同提到某个词不再直接视为观点一致。只有相似主张且立场相同才生成共识候选。评分是规则与相似度结合的辅助评价，不应描述为绝对客观评分；情绪稳定性和多样性仅作为诊断指标，不进入综合质量分。

## 8. 前端展示

[app.py](./app.py) 展示：

- 情绪模型三模型指标
- 资料情绪识别结果
- 六维 latent states
- 每条发言的情绪和置信度
- Agent 逐轮情绪变化折线图
- Agent 语义相似度热力图
- 多维评分雷达图
- 共识、分歧、总结性最终结论和结构化报告

## 9. 训练与验证

```bash
python train/train_emotion_classifier.py --output-dir models/emotion_classifier
.\train\setup_xpu_env.ps1
.\train\run_strongest_pipeline.ps1
bash train/run_local_gpu_pipeline.sh
python train/evaluate_emotion_classifier.py --model-dir models/emotion_classifier
python -m src.experiment_runner --mode emotion --output outputs/experiments/emotion_ablation.json
python -m src.experiment_runner --mode system --output outputs/experiments/system_ablation.json
pytest -q
streamlit run app.py
```

## 10. 文件职责

| 文件 | 作用 |
|---|---|
| `train/train_emotion_classifier.py` | 清洗、去重、污染控制、三模型训练与自动模型选择 |
| `train/train_transformer_emotion_classifier.py` | MacBERT-large强模型微调与严格评测 |
| `src/transformer_emotion_classifier.py` | Transformer主模型推理接口 |
| `src/conclusion_generator.py` | 有据草稿、LLM润色和一致性校验 |
| `train/evaluate_emotion_classifier.py` | 最终测试集整段/分句部署策略评测 |
| `src/smp_preprocess.py` | SMP2020 TXT/XLSX统一清洗、JSONL转换与统计 |
| `src/emotion_classifier.py` | 本地模型加载与统一情绪预测接口 |
| `src/state_extractor.py` | 生成六维动态状态并接收资料情绪 |
| `src/debate_agent.py` | 生成发言、预测情绪并更新状态 |
| `src/debate_manager.py` | 多轮调度和情绪轨迹聚合 |
| `src/debate_analyzer.py` | 时序论证与交锋分析 |
| `src/evaluator.py` | 多维评分和终态检查 |
| `src/report_generator.py` | 带情绪轨迹的结构化报告 |

## 11. 技术边界

- SMP2020-EWECT 只监督 emotion，不监督 Persona、belief、goal、value 或 stance。
- Persona 是系统模板，不是真实用户画像。
- Latent states 是可解释中间表示，不等同于真实心理状态。
- 资料情绪与 Agent 情绪分开保存。
- 所有系统消融条件都会重新生成讨论文本。
- 早期 Pchatbot 与旧版分析实现已迁移至 `legacy/`。
