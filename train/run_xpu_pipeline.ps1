$ErrorActionPreference = "Stop"

$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HUB_DOWNLOAD_TIMEOUT = "600"
$env:HF_HUB_ETAG_TIMEOUT = "60"
$env:HF_HUB_DISABLE_XET = "1"
$env:TOKENIZERS_PARALLELISM = "false"

function Invoke-Python {
  $pipelineInput = @($input)
  if ($pipelineInput.Count -gt 0) {
    $pipelineInput | & python @args
  } else {
    & python @args
  }
  if ($LASTEXITCODE -ne 0) {
    throw "Python command failed with exit code $LASTEXITCODE"
  }
}

Write-Host "Checking Intel XPU..."
@'
import torch

print("PyTorch:", torch.__version__)
print("XPU available:", hasattr(torch, "xpu") and torch.xpu.is_available())
assert hasattr(torch, "xpu") and torch.xpu.is_available(), (
    "当前PyTorch不是XPU版本，或Intel显卡驱动不可用。先运行 train/setup_xpu_env.ps1。"
)
print("XPU:", torch.xpu.get_device_name(0))
print("BF16 supported:", getattr(torch.xpu, "is_bf16_supported", lambda: True)())
'@ | Invoke-Python -

Write-Host "Downloading MacBERT-large through Hugging Face mirror..."
Invoke-Python train/download_hf_model.py `
  --repo-id hfl/chinese-macbert-large `
  --local-dir models/pretrained/chinese-macbert-large `
  --endpoint $env:HF_ENDPOINT `
  --max-workers 4

Write-Host "Training MacBERT-large on Intel XPU..."
Invoke-Python train/train_transformer_emotion_classifier.py `
  --model-name models/pretrained/chinese-macbert-large `
  --output-dir models/emotion_transformer `
  --device xpu `
  --bf16 `
  --epochs 5 `
  --batch-size 1 `
  --eval-batch-size 1 `
  --gradient-accumulation-steps 16 `
  --max-length 192 `
  --optim adamw_torch

Write-Host "Running project tests..."
Invoke-Python -m pytest -q

Write-Host "XPU training completed. Start the client with: streamlit run app.py"
