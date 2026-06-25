# PPT 素材：融合微博情绪识别与多Agent协同机制的虚拟圆桌

## 推荐15页结构

1. 项目标题与问题背景  
   用户难以及时组织不同立场的人围绕复杂议题深入讨论。

2. 系统目标  
   模板 Persona 多Agent讨论 + 情绪动态识别 + Debatrix式分析。

3. 数据集说明  
   SMP2020-EWECT 包含通用微博和疫情微博，六类情绪标签；不包含稳定用户ID。

4. 技术边界  
   SMP2020只训练emotion；Persona来自系统模板，不声称为真实用户画像。

5. 系统流程图  
   数据集 → 情绪模型 → 动态latent states → 多Agent圆桌 → 情绪轨迹与讨论报告。

6. 数据预处理  
   读取JSON、文本清洗、标签统计、训练/验证划分。

7. 基线与强模型  
   MultinomialNB、LogisticRegression、LinearSVC作为可复现基线；MacBERT-large作为效果优先主模型。

8. 模型结果  
   严格主验证集上LogisticRegression Macro-F1 0.6347，为自动选择的最佳模型；LinearSVC Accuracy 0.6992略高。

9. 本机GPU MacBERT-large微调策略  
   不依赖计算服务器；使用类别加权损失、label smoothing、warmup、混合精度、梯度检查点与early stopping。

10. Persona与latent states  
    长期模板persona与topic-specific动态状态分离。

11. 动态emotion更新  
    资料情绪与Agent情绪分离；每条Agent发言后调用情绪模型，更新动态states并记录轨迹。

12. 客户端式讨论界面  
    工作台展示多轮发言与追问；技术统计收进高级分析页面。

13. 分析界面  
    情绪轨迹折线图、语义相似度热力图、雷达评分和交锋关系。

14. 创新点与局限性  
    真实监督情绪模型接入状态更新；Persona仍为模板；情绪置信度未严格校准。

15. 总结与未来工作  
    增加多随机种子集成、概率校准、真实用户历史数据和人工评价。

## 答辩核心表述

> 本项目没有把SMP2020-EWECT误用为Persona数据集。它被用于训练一个真实的中文微博六分类情绪识别模型；MacBERT-large是效果优先主模型，线性分类器是可复现基线。Agent长期persona来自系统模板；资料情绪与Agent情绪分离，每次发言后动态更新状态。最终结论先由规则生成有据草稿，再由LLM受约束润色并执行一致性校验。
