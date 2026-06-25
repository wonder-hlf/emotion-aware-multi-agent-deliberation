# Pchatbot 原始数据目录

原始 Pchatbot 数据体积较大，不随课程项目代码提交。请从 Pchatbot 官方发布地址获取数据，并将解压后的文件放入本目录。

官方仓库：

https://github.com/qhjqhj00/SIGIR2021-Pchatbot

官方仓库说明：Pchatbot 包含 `PchatbotW` 与 `PchatbotL` 两个子集，分别来自微博与司法论坛；数据需填写申请表并通过邮件获取百度网盘下载链接与密码。

官方原始格式为六列 tab 分隔：

```text
Post \t Post_user_id \t Post_timestamp \t Response \t Response_user_id \t Response_timestamp
```

本项目默认使用 `Response_user_id` 作为匿名用户 ID，使用 `Post` 作为 context，使用 `Response` 作为 response。

仓库内的 `sample_pchatbot.jsonl` 是人工构造的脱敏格式样例，仅用于快速验证清洗、聚合、Persona、Latent States 和 SFT 数据构造流程，不属于真实 Pchatbot 数据。

运行示例：

```bash
python -m src.preprocess --input data/raw/pchatbot/sample_pchatbot.jsonl --output-dir data/processed/sample
```

真实官方解压文件示例：

```bash
python -m src.preprocess \
  --input data/raw/pchatbot/PchatbotW.release_ver \
  --raw-format pchatbot-tsv \
  --output-dir data/processed
```
