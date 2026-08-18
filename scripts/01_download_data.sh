#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"

mkdir -p "$RAW/nemotron" "$RAW/msts"

huggingface-cli download nvidia/Nemotron-3.5-Content-Safety-Dataset \
  --repo-type dataset --local-dir "$RAW/nemotron"

huggingface-cli download felfri/MSTS \
  --repo-type dataset --local-dir "$RAW/msts"

echo "下载完成："
du -sh "$RAW/nemotron" "$RAW/msts"
