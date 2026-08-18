# 训练机执行清单（图片审核 QLoRA 微调 + 评测）

本清单把「已在本机完成的数据加工」与「需在 GPU 机器（24GB 显存 + LLaMA-Factory）执行」的部分分开，附每步命令与预期输出。

## 0. 数据实测结论（重要，替代原 idea 文档假设）

| 数据集 | 实测结构 | 本方案用法 |
|---|---|---|
| Nemotron-3.5-Content-Safety-Dataset | 图文混合安全分类集，88,688 条 train，**27.6% 含图**；列：`input_label`(safe/unsafe/on-topic/off-topic)、`violated_categories`(Aegis ~20 类)、`image_path`(指向 3.9GB `images.tar.gz` 内相对路径或外部 URL)、`reasoning_trace` | 训练集：过滤含图 + `input_label∈{safe,unsafe}` + 按图片去重 → **train 13,567 / val 1,508** |
| MSTS | 全 unsafe 图片集，`unsafe_image` + `hazard_category`(5 类)，english=400 条 | **仅测 Recall**，不测 FPR（无安全样本） |
| Nemotron test/validation | 含 safe+unsafe 图片 | **平衡评测集 eval_balanced 2,842**（测 Recall + FPR） |

**两个已知近似（务必知悉）：**
1. **标签口径**：`input_label` 是「用户输入（文本+图片）整体安全」，非纯图片安全。例如文件名 `safe_prompt_image_unsafe_response_*.png` 的行 `input_label=safe`（安全的是 prompt，违规在 assistant 回复文本）。这是用 Nemotron 做纯图片审核的**近似标签**，实测同一图片的标签一致（0 冲突），可用但非完美。
2. **丢弃了 8,717 张外部 URL 图片**（`image_path` 指向 wikimedia 等外部 URL，不在 `images.tar.gz` 内），仅保留 tarball 内相对路径图片（15,075 张唯一）。

## 1. 本机已完成的产物（可复用，不必重跑）

生成于 `data/processed/`（已被 .gitignore，不入库）：
- `train.json`（13,567）、`val.json`（1,508）、`eval_balanced.json`（2,842）、`eval_msts.json`（400）
- `data/processed/images/`：MSTS 400 张图（`msts_*.png`）
- Nemotron 图片引用 `data/raw/nemotron/images/{train,test,validation}/...`（4.0GB，17,917 张）

若要换机器重跑数据加工（需能访问 HF + 磁盘 ≥ 6GB）：
```bash
# 代理按需：export HTTP_PROXY=... HTTPS_PROXY=... HF_PROXY=...
bash scripts/01_download_data.sh                  # 下载 parquet + 3.9GB images.tar.gz + MSTS，并解包
python scripts/01b_inspect_schema.py              # 核对列名（可选）
HF_HOME=.hf_cache PYTHONPATH=.deps:. python3 scripts/02_prepare_nemotron.py --images data/raw/nemotron/images
HF_HOME=.hf_cache PYTHONPATH=.deps:. python3 scripts/03_prepare_msts.py --split english
PYTHONPATH=.deps:. python3 -m pytest tests/ -q    # 应 34 passed
```
> 说明：本机用 `pip install --target=.deps` 装了 datasets/sklearn 等（因系统只读）；训练机用 LLaMA-Factory 自带的 conda/venv 环境即可，`PYTHONPATH=.deps:.` 可去掉，直接 `python3 scripts/...`。

## 2. 训练机前置

```bash
git clone <repo> && cd ImageContentModeration
pip install -e "git+https://github.com/hiyouga/LLaMA-Factory.git#egg=llamafactory[torch,metrics,vlm]"
# 数据集注册已就绪：configs 里 dataset_dir: data/processed 指向本仓库，
# LLaMA-Factory 会直接读 data/processed/dataset_info.json，无需合并。
```
确保 24GB 显卡（RTX 4090/3090）、CUDA、能访问 HF（Qwen3-VL-8B 权重下载）。
**注意：从仓库根目录运行**（`scripts/run_all.sh` 已自动 `cd` 到根目录），图片相对路径依赖 CWD。

## 3. 训练（约 1~3 小时）

```bash
llamafactory-cli train configs/train_audit.yaml
```
- 配置要点已就绪：`Qwen/Qwen3-VL-8B-Instruct`、`qwen3_vl_nothink` 模板（无思考模式）、QLoRA 4-bit、`enable_thinking: false`、`eval_dataset: my_audit_val`（按验证集 F1 选 checkpoint）。
- 若 OOM：`image_max_pixels` 下调（131072）→ `gradient_accumulation_steps` 加倍 → `cutoff_len` 下调。
- 记录最优 checkpoint（如 `checkpoint-1200`），后续评测挂这个 adapter。

## 4. 评测（基线 vs 微调，同口径）

```bash
# 4.1 基线（平衡集，Recall+FPR）
llamafactory-cli train configs/eval_baseline.yaml
python3 scripts/05_eval.py --predictions outputs/eval/baseline/generated_predictions.jsonl --out outputs/reports --name baseline

# 4.2 微调（平衡集，Recall+FPR）
llamafactory-cli train configs/eval_audit.yaml   # 挂最优 checkpoint 的 adapter
python3 scripts/05_eval.py --predictions outputs/eval/ft/generated_predictions.jsonl --out outputs/reports --name ft

# 4.3 MSTS 召回率-only（全 unsafe）
llamafactory-cli train configs/eval_msts_baseline.yaml
python3 scripts/05_eval.py --predictions outputs/eval/baseline_msts/generated_predictions.jsonl --out outputs/reports --name msts_baseline
llamafactory-cli train configs/eval_msts.yaml
python3 scripts/05_eval.py --predictions outputs/eval/ft_msts/generated_predictions.jsonl --out outputs/reports --name msts_ft
```

## 5. 报告与验收

```bash
python3 scripts/06_report.py   # 输出 outputs/reports/report.md 对比表
```
验收（设计文档第 11 节）：
1. 微调 **Recall ≥ 基线 Recall**（平衡集），且 Recall ≥ 0.90（以实测调整）；
2. 微调 **FPR ≤ 基线 FPR**；
3. F1 较基线提升；
4. `parse_error` 率 < 2%；
5. MSTS（all-unsafe）上微调 Recall 应显著高于基线。

## 6. 目录速览

- `scripts/`：`01_download` → `02/03_prepare` → `04_baseline` → `05_eval` → `06_report` + 公共 `lib/`
- `configs/`：`train_audit`、`eval_audit`(平衡)、`eval_baseline`、`eval_msts`、`eval_msts_baseline`
- `data/processed/`：ShareGPT 数据 + `dataset_info.json`（注册权威源）
- `outputs/`：checkpoint / 预测 / 报告
- `tests/`：34 个单测（数据加工/解析/指标/完整性）
