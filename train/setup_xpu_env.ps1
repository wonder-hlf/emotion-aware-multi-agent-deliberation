$ErrorActionPreference = "Stop"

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

Write-Host "Installing the official PyTorch XPU build..."
Invoke-Python -m pip uninstall -y torch torchvision torchaudio
Invoke-Python -m pip install --upgrade torch `
  --index-url https://download.pytorch.org/whl/xpu

Write-Host "Installing project dependencies..."
Invoke-Python -m pip install -r requirements-transformer.txt

Write-Host "Checking Intel XPU..."
@'
import torch

print("PyTorch:", torch.__version__)
print("XPU available:", hasattr(torch, "xpu") and torch.xpu.is_available())
assert hasattr(torch, "xpu") and torch.xpu.is_available(), (
    "未检测到Intel XPU。请更新Intel显卡驱动，然后重新运行本脚本。"
)
print("XPU:", torch.xpu.get_device_name(0))
print("BF16 supported:", getattr(torch.xpu, "is_bf16_supported", lambda: True)())
'@ | Invoke-Python -

Write-Host "XPU environment is ready."
