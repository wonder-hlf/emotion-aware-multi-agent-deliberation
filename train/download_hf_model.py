from __future__ import annotations

import argparse
import os
import time
from pathlib import Path


REQUIRED_FILES = ("config.json", "vocab.txt", "pytorch_model.bin")
MINIMUM_FILE_SIZES = {
    "config.json": 100,
    "vocab.txt": 10_000,
    "pytorch_model.bin": 100 * 1024 * 1024,
}
OPTIONAL_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
)


def _direct_download(repo_id: str, target: Path, endpoint: str) -> None:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session = requests.Session()
    session.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=5,
                connect=5,
                read=5,
                backoff_factor=2,
                status_forcelist=(429, 500, 502, 503, 504),
                allowed_methods=("GET",),
            )
        ),
    )

    for filename in REQUIRED_FILES + OPTIONAL_FILES:
        output = target / filename
        minimum_size = MINIMUM_FILE_SIZES.get(filename, 1)
        if output.exists() and output.stat().st_size >= minimum_size:
            print(f"已存在，跳过：{filename}")
            continue

        partial = output.with_suffix(output.suffix + ".part")
        if output.exists() and output.stat().st_size > 0:
            if not partial.exists() or output.stat().st_size > partial.stat().st_size:
                output.replace(partial)
            else:
                output.unlink()
        downloaded = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={downloaded}-"} if downloaded else {}
        url = f"{endpoint.rstrip('/')}/{repo_id}/resolve/main/{filename}?download=true"
        print(f"镜像直链下载：{filename}，已下载 {downloaded / 1024 / 1024:.1f} MB")

        with session.get(url, headers=headers, stream=True, timeout=(30, 600)) as response:
            if response.status_code == 404 and filename in OPTIONAL_FILES:
                print(f"镜像中不存在可选文件，跳过：{filename}")
                continue
            response.raise_for_status()
            append = downloaded > 0 and response.status_code == 206
            mode = "ab" if append else "wb"
            if downloaded and not append:
                print(f"服务器未接受断点续传，将重新下载：{filename}")
            current_size = downloaded if append else 0
            last_report_size = current_size
            last_report_time = time.monotonic()
            with partial.open(mode) as handle:
                for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                    if chunk:
                        handle.write(chunk)
                        current_size += len(chunk)
                        now = time.monotonic()
                        if (
                            current_size - last_report_size >= 128 * 1024 * 1024
                            or now - last_report_time >= 30
                        ):
                            print(f"下载进度：{filename} {current_size / 1024 / 1024:.1f} MB")
                            last_report_size = current_size
                            last_report_time = now
        partial.replace(output)
        print(f"下载完成：{filename} ({output.stat().st_size / 1024 / 1024:.1f} MB)")


def _validate_model_dir(target: Path) -> None:
    missing = [
        filename
        for filename in REQUIRED_FILES
        if not (target / filename).exists()
        or (target / filename).stat().st_size < MINIMUM_FILE_SIZES[filename]
    ]
    if missing:
        raise RuntimeError(f"模型目录不完整，缺少：{', '.join(missing)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="通过指定Hugging Face端点下载并缓存模型")
    parser.add_argument("--repo-id", default="hfl/chinese-macbert-large")
    parser.add_argument("--local-dir", default="models/pretrained/chinese-macbert-large")
    parser.add_argument("--endpoint", default=os.getenv("HF_ENDPOINT", "https://hf-mirror.com"))
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    # huggingface_hub在import时读取这些变量，必须先配置。
    os.environ["HF_ENDPOINT"] = args.endpoint
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    target = Path(args.local_dir)
    target.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            repo_id=args.repo_id,
            local_dir=target,
            max_workers=args.max_workers,
        )
        print(f"Hub API下载完成：{path}")
    except Exception as exc:
        print(f"Hub API下载失败，将使用镜像直链兜底：{exc}")
        _direct_download(args.repo_id, target, args.endpoint)

    _validate_model_dir(target)
    print(f"模型已完整下载到：{target.resolve()}")


if __name__ == "__main__":
    main()
