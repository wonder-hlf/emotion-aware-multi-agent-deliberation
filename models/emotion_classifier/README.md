# SMP2020-EWECT 微博情绪分类模型

数据来源：项目根目录 `评测数据集/`。

严格训练流程：

- 通用微博训练集：27,768 条
- 疫情微博训练集：8,606 条
- 清洗后原始训练样本：36,322 条
- split 内去重并删除标签冲突平票后：34,402 条

主验证集会进一步排除与训练集重复的文本，共 3,570 条；主测试集共 7,237 条。

模型对比结果：

| 模型 | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 |
|---|---:|---:|---:|---:|
| CountVectorizer + MultinomialNB | 0.6599 | 0.5977 | 0.5820 | 0.5809 |
| Char TF-IDF + LogisticRegression | 0.6983 | 0.6247 | **0.6502** | **0.6347** |
| Char TF-IDF + LinearSVC | **0.6992** | **0.6332** | 0.6322 | 0.6320 |

系统按主验证集 Macro-F1 自动选择字符级 TF-IDF `(2,4)` + LogisticRegression。

文件说明：

- `vectorizer.pkl`：当前最佳模型对应向量器
- `classifier.pkl`：当前最佳分类器
- `tfidf_vectorizer.pkl`：LinearSVC 对应向量器
- `linear_svc.pkl`：六分类 LinearSVC
- `logistic_regression.pkl`：六分类 LogisticRegression
- `label2id.json`：标签映射
- `metrics.json`：三模型评估指标、分类报告和混淆矩阵

重新训练：

```bash
python train/train_emotion_classifier.py --output-dir models/emotion_classifier
python train/evaluate_emotion_classifier.py --model-dir models/emotion_classifier
```

模型通过 joblib 保存，应使用 `requirements.txt` 中锁定的 scikit-learn 版本训练和运行。
