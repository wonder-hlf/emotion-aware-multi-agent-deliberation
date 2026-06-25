#!/bin/bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-600}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export TOKENIZERS_PARALLELISM=false

python -m pip install -r requirements-transformer.txt

python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("XPU available:", hasattr(torch, "xpu") and torch.xpu.is_available())
assert torch.cuda.is_available() or (hasattr(torch, "xpu") and torch.xpu.is_available()), "未检测到CUDA或Intel XPU"
PY

python -m pytest -q

python train/download_hf_model.py \
  --repo-id hfl/chinese-macbert-large \
  --local-dir models/pretrained/chinese-macbert-large \
  --endpoint "${HF_ENDPOINT}"

python train/train_transformer_emotion_classifier.py \
  --model-name models/pretrained/chinese-macbert-large \
  --output-dir models/emotion_transformer \
  --device auto \
  --epochs 5 \
  --batch-size 1 \
  --eval-batch-size 1 \
  --gradient-accumulation-steps 16

python -m pytest -q

echo "Local GPU training completed. Start the client with: streamlit run app.py"
