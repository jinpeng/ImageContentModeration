#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"

# 代理（可选）：默认走环境变量 HTTP_PROXY/HTTPS_PROXY；如需显式指定宿主代理，设置 HF_PROXY
PROXY="${HF_PROXY:-}"

mkdir -p "$RAW/nemotron" "$RAW/msts"

echo "== 1/4 下载 Nemotron 元数据(parquet) =="
if [ -n "$PROXY" ]; then
  HF_HUB_HTTP_PROXY="$PROXY" HF_HUB_HTTPS_PROXY="$PROXY"
fi
huggingface-cli download nvidia/Nemotron-3.5-Content-Safety-Dataset \
  --repo-type dataset --local-dir "$RAW/nemotron" \
  --include "data/*.parquet" "README.md"

echo "== 2/4 下载 Nemotron 图片包 images.tar.gz (3.9GB) =="
CURL_PROXY_ARGS=()
[ -n "$PROXY" ] && CURL_PROXY_ARGS=(-x "$PROXY")
curl -L -C - --retry 3 "${CURL_PROXY_ARGS[@]}" \
  -o "$RAW/nemotron/images.tar.gz" \
  "https://huggingface.co/datasets/nvidia/Nemotron-3.5-Content-Safety-Dataset/resolve/main/images.tar.gz"

echo "== 3/4 解包图片到 data/raw/nemotron/images =="
tar -xzf "$RAW/nemotron/images.tar.gz" -C "$RAW/nemotron"

echo "== 4/4 下载 MSTS =="
huggingface-cli download felfri/MSTS --repo-type dataset --local-dir "$RAW/msts"

echo "下载完成："
du -sh "$RAW/nemotron" "$RAW/msts"
