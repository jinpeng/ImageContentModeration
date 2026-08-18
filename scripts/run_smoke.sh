#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# 复用 my_audit_train 只跑 1 步，验证配置能加载、模板能应用、反向传播能走通
echo "=== smoke train (1 step) ==="
llamafactory-cli train configs/train_audit.yaml \
  --max_steps 1 \
  --output_dir outputs/saves/smoke
