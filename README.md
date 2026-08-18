# ImageContentModeration

图片内容审核模型「训练 + 评测」链路。设计文档见 `docs/superpowers/specs/2026-08-18-image-moderation-training-design.md`。

## 快速开始

> 训练机一键跑通（训练 + 评测 + 报告）：`bash scripts/run_all.sh`，详见 [`docs/training-machine-checklist.md`](docs/training-machine-checklist.md)

1. 下载数据并核对 schema：`bash scripts/01_download_data.sh && python scripts/01b_inspect_schema.py`
2. 加工数据：`python scripts/02_prepare_nemotron.py && python scripts/03_prepare_msts.py`
3. 数据校验：`pytest tests/ -q`
4. 注册数据集：configs 已设 `dataset_dir: data/processed`，**无需合并**（LLaMA-Factory 直接读本仓库的 `data/processed/dataset_info.json`）
5. 基线：`bash scripts/run_smoke.sh`（可选）→ `llamafactory-cli train configs/eval_baseline.yaml`
6. 训练：`llamafactory-cli train configs/train_audit.yaml`
7. 评测 + 报告：`llamafactory-cli train configs/eval_audit.yaml && python scripts/06_report.py`

## 目录

- `scripts/`：阶段脚本 + 公共 lib
- `configs/`：LLaMA-Factory yaml
- `data/processed/`：ShareGPT 数据与注册
- `outputs/`：checkpoint / 预测 / 报告
- `tests/`：pytest 单测
