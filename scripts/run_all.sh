#!/usr/bin/env bash
set -euo pipefail

# 一键跑通：训练 → 基线/微调评测（平衡集 + MSTS 召回）→ 报告
# 用法：
#   bash scripts/run_all.sh                  # 完整流程（训练 + 评测 + 报告）
#   bash scripts/run_all.sh --skip-train     # 跳过训练，直接评测（需已训练）
#   bash scripts/run_all.sh --checkpoint checkpoint-1200   # 用指定 checkpoint 评测
#   bash scripts/run_all.sh --adapter outputs/saves/xxx     # 用指定 adapter 目录评测
#
# 前置：
#   1. 已生成 data/processed/{train,val,eval_balanced,eval_msts}.json（见训练机清单）
#   2. 已把 data/processed/dataset_info.json 的 4 个条目合并进 LLaMA-Factory 的 data/dataset_info.json
#   3. 已安装 llamafactory-cli，且能访问 HF（下载 Qwen3-VL-8B 权重）

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TRAIN_OUT="outputs/saves/qwen3vl-8b-qlora-audit-v1"
ADAPTER="$TRAIN_OUT"
SKIP_TRAIN=0

usage() {
  cat <<'EOF'
用法:
  bash scripts/run_all.sh                     # 完整流程（训练 + 评测 + 报告）
  bash scripts/run_all.sh --skip-train        # 跳过训练，直接评测（需已训练）
  bash scripts/run_all.sh --checkpoint checkpoint-1200   # 用指定 checkpoint 评测
  bash scripts/run_all.sh --adapter outputs/saves/xxx    # 用指定 adapter 目录评测
前置:
  1. 已生成 data/processed/{train,val,eval_balanced,eval_msts}.json
  2. 已把 data/processed/dataset_info.json 的 4 个条目合并进 LLaMA-Factory 的 data/dataset_info.json
  3. 已安装 llamafactory-cli 且能访问 HF
EOF
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-train) SKIP_TRAIN=1; shift ;;
    --checkpoint) ADAPTER="$TRAIN_OUT/$2"; shift 2 ;;
    --adapter) ADAPTER="$2"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "未知参数: $1" >&2; usage ;;
  esac
done

echo "== 0. 环境检查 =="
command -v llamafactory-cli >/dev/null 2>&1 || { echo "未找到 llamafactory-cli，请先安装 LLaMA-Factory" >&2; exit 1; }
for f in data/processed/train.json data/processed/val.json data/processed/eval_balanced.json data/processed/eval_msts.json; do
  [ -f "$f" ] || { echo "缺少 $f，请先跑数据加工（见 docs/training-machine-checklist.md）" >&2; exit 1; }
done
echo "数据与 llamafactory-cli 就绪。"

echo ""
echo "== 1. 训练（QLoRA） =="
if [ "$SKIP_TRAIN" -eq 1 ]; then
  echo "跳过训练（--skip-train）"
else
  llamafactory-cli train configs/train_audit.yaml
fi

echo ""
echo "== 2. 解析 adapter =="
if [ -f "$ADAPTER/adapter_model.safetensors" ]; then
  : # 目录根即最终 adapter
elif [ "$ADAPTER" = "$TRAIN_OUT" ] && [ -d "$TRAIN_OUT" ]; then
  latest="$(ls -d "$TRAIN_OUT"/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)"
  if [ -n "$latest" ]; then
    ADAPTER="$latest"
    echo "自动选用最新 checkpoint: $ADAPTER"
  fi
fi
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "找不到 adapter_model.safetensors: $ADAPTER" >&2; echo "请用 --adapter <目录> 或 --checkpoint <名> 指定" >&2; exit 1; }
echo "使用 adapter: $ADAPTER"

echo ""
echo "== 3. 基线评测（平衡集，Recall+FPR） =="
llamafactory-cli train configs/eval_baseline.yaml
python3 scripts/05_eval.py --eval-json data/processed/eval_balanced.json --predictions outputs/eval/baseline/generated_predictions.jsonl --out outputs/reports --name baseline

echo ""
echo "== 4. 微调评测（平衡集，Recall+FPR） =="
llamafactory-cli train configs/eval_audit.yaml --adapter_name_or_path "$ADAPTER"
python3 scripts/05_eval.py --eval-json data/processed/eval_balanced.json --predictions outputs/eval/ft/generated_predictions.jsonl --out outputs/reports --name ft

echo ""
echo "== 5. MSTS 召回率评测（全 unsafe，仅 Recall） =="
llamafactory-cli train configs/eval_msts_baseline.yaml
python3 scripts/05_eval.py --eval-json data/processed/eval_msts.json --predictions outputs/eval/baseline_msts/generated_predictions.jsonl --out outputs/reports --name msts_baseline
llamafactory-cli train configs/eval_msts.yaml --adapter_name_or_path "$ADAPTER"
python3 scripts/05_eval.py --eval-json data/processed/eval_msts.json --predictions outputs/eval/ft_msts/generated_predictions.jsonl --out outputs/reports --name msts_ft

echo ""
echo "== 6. 生成报告 =="
python3 scripts/06_report.py --baseline outputs/reports/baseline_metrics.json --ft outputs/reports/ft_metrics.json --out outputs/reports/report.md
python3 scripts/06_report.py --baseline outputs/reports/msts_baseline_metrics.json --ft outputs/reports/msts_ft_metrics.json --out outputs/reports/report_msts.md

echo ""
echo "完成。"
echo "  平衡集对比: outputs/reports/report.md"
echo "  MSTS 召回:  outputs/reports/report_msts.md"
