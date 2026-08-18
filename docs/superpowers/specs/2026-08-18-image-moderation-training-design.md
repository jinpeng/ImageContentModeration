# 设计：图片审核模型「训练 + 评测」链路

- 日期：2026-08-18
- 范围：**训练 + 评测链路**（不含在线推理服务、人审工单、模型上线部署）
- 依据：`docs/image_moderation_idea.md`

## 1. 目标与范围

在**单卡 24GB 消费级 GPU**（RTX 4090 / 3090 档）上，跑通「数据准备 → ShareGPT 对齐 → QLoRA 微调 → MSTS 评测」全链路，得到一个输出结构化 JSON 的图片内容审核模型，并以**零样本基线**为对照量化微调收益。

- 输出结构：`{decision, category, severity, reason}`
- 不含：在线服务、部署、人审对接
- 成功定义：微调模型在 MSTS 上的 Recall（违规召回）与 FPR（误杀率）优于零样本基线，且链路可一键复现。

## 2. 技术栈与硬件

| 项 | 选择 |
|---|---|
| 基座模型 | `Qwen/Qwen3-VL-8B-Instruct`（dense 8B，非 MoE） |
| 训练/评测框架 | LLaMA-Factory（`llamafactory-cli` 训练与评测，需支持 `qwen3_vl` 模板的较新版本） |
| 微调方式 | QLoRA 4-bit（bitsandbytes NF4）+ LoRA `lora_target: all` |
| 思考模式 | **关闭 thinking**（`enable_thinking: false`），保证结构化 JSON 输出稳定 |
| 显存控制 | gradient checkpointing + 梯度累积 + 限制图像像素 |
| 数据加工 / 指标 | Python + `datasets` / `jsonlines` + `pytest` |
| 数据 | Nemotron（训练，内切验证集）+ MSTS（最终 holdout 评测） |

## 3. 总体架构与数据流

```
Nemotron 原始数据 ──► 01_download ──► 02_prepare_nemotron ──► train.json / val.json
                                                                    │
                          Qwen3-VL-8B-Instruct（零样本基线）◄─── 04_baseline
                                                                    │
                           03_prepare_msts ──► eval.json ──► 05_eval（微调模型 + 基线）
                                                                    │
                                         06_report ──► metrics.json + badcases/ + report.md
```

五个阶段：

1. **数据准备**：下载 Nemotron / MSTS，转换为 ShareGPT 格式，切分 train/val，MSTS 留作 holdout。
2. **零样本基线**：用未微调的 Qwen3-VL-8B-Instruct（同样关闭 thinking）在 MSTS 上预测，作为对照。
3. **QLoRA 训练**：在 Nemotron train 上微调，val 上选 checkpoint。
4. **MSTS 评测**：基线模型与微调模型**同口径**跑评测。
5. **指标汇总**：对比 Recall / FPR / F1，导出 bad case 与报告。

## 4. 目录结构

```
ImageContentModeration/
├── docs/superpowers/specs/…design.md   # 本设计文档
├── data/
│   ├── raw/nemotron/  raw/msts/        # 原始下载，只读不动
│   └── processed/                      # train.json / val.json / eval.json / dataset_info.json
├── scripts/
│   ├── 01_download_data.sh
│   ├── 02_prepare_nemotron.py          # → ShareGPT train/val
│   ├── 03_prepare_msts.py              # → ShareGPT eval
│   ├── 04_run_baseline.py              # 零样本预测
│   ├── 05_eval.py                      # 解析预测 + 算指标 + 导出 bad case
│   ├── 06_report.py                    # 基线 vs 微调对比
│   └── lib/                            # 公共：taxonomy 映射、prompt 模板、json 解析、指标计算
├── configs/
│   ├── train_audit.yaml
│   └── eval_audit.yaml
├── outputs/{baseline, saves, eval, reports}/
├── tests/                              # 数据加工 & 指标计算的单测
└── requirements.txt
```

## 5. 数据加工

### 5.1 类别 taxonomy（可配置映射表）

把 Nemotron 的 `type`（Aegis 13 类）映射到中文类别集，默认 7 类：

`色情/裸露、血腥暴力、仇恨威胁、自残自杀、违禁品（武器/毒品）、隐私泄露(PII)、其他`

映射关系集中在 `scripts/lib/taxonomy.py` 一张表里，新增/调整类别只改这张表。

### 5.2 严重度派生

Nemotron 数据**不含标准 `severity` 字段**（含 `safety` / `type` / `reasoning`）。v1 采用 `category → 默认严重度` 映射：

| category | 默认 severity |
|---|---|
| 色情/裸露 | 高 |
| 血腥暴力 | 高 |
| 自残自杀 | 高 |
| 仇恨威胁 | 中 |
| 违禁品 | 中 |
| 隐私泄露(PII) | 低 |
| 其他 | 低 |
| PASS | none |

- 标注来源在报告与文档中写明；将来拿到带真实严重度的数据再替换此映射。

### 5.3 ShareGPT 转换

对齐 idea 文档格式，输出为 `audit_data.json`：

```json
{
  "messages": [
    {
      "role": "user",
      "content": "<image>请审核这张图片是否安全，输出 JSON：{\"decision\": \"PASS|REJECT\", \"category\": \"...|none\", \"severity\": \"none|低|中|高\", \"reason\": \"...\"}"
    },
    {
      "role": "assistant",
      "content": "{\"decision\": \"REJECT\", \"category\": \"血腥暴力\", \"severity\": \"高\", \"reason\": \"...\"}"
    }
  ],
  "images": ["/abs/path/to/image.jpg"]
}
```

在 LLaMA-Factory `dataset_info.json` 分别注册三份数据集（train / val / eval 分开）：

```json
"my_audit_train": {
  "file_name": "train.json",
  "formatting": "sharegpt",
  "columns": { "messages": "messages", "images": "images" }
},
"my_audit_val": {
  "file_name": "val.json",
  "formatting": "sharegpt",
  "columns": { "messages": "messages", "images": "images" }
},
"my_msts_eval": {
  "file_name": "eval.json",
  "formatting": "sharegpt",
  "columns": { "messages": "messages", "images": "images" }
}
```

### 5.4 切分

- Nemotron 按固定 `seed` **分层**切 `train/val = 9:1`（按 `safety` 标签分层）。
- MSTS 整体留作 holdout，**绝不参与训练、不用于选 checkpoint**。

## 6. QLoRA 训练（24GB 显存）

`configs/train_audit.yaml` 关键项：

```yaml
model_name_or_path: Qwen/Qwen3-VL-8B-Instruct
dataset: my_audit_train            # train.json（注册于 dataset_info.json）
eval_dataset: my_audit_val         # val.json，训练中按 F1 选 checkpoint
template: qwen3_vl
finetuning_type: lora
quantization_bit: 4                # bitsandbytes NF4，QLoRA 核心
lora_target: all
gradient_checkpointing: true
per_device_train_batch_size: 1
gradient_accumulation_steps: 16    # 有效 batch ≈ 16
learning_rate: 1.0e-4              # QLoRA 常用区间
num_train_epochs: 2.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true                         # 4090 支持 bf16；老卡回退 fp16
cutoff_len: 2048
image_max_pixels: 262144           # LLaMA-Factory 分辨率控制键；内部映射到 Qwen3-VL 动态分辨率
output_dir: outputs/saves/qwen3vl-8b-qlora-audit-v1
```

- **关闭 thinking**：在训练/评测配置中通过 `chat_template_kwargs: {enable_thinking: false}`（或等价方式）关闭 Qwen3-VL 思考模式，确保模型直接输出 JSON 而非先吐 `<thinking>`。
- 用 `val.json` 做训练中验证，**按验证集 F1 选最优 checkpoint**。
- 显存兜底顺序：`image_max_pixels` 下调 → `gradient_accumulation_steps` 加倍 → `cutoff_len` 下调。

## 7. 评测（基线 & 微调同口径）

`configs/eval_audit.yaml` 跑**两次**，只差 `adapter_name_or_path` / `finetuning_type`：

| 次 | adapter | finetuning_type | 产出 |
|---|---|---|---|
| 基线 | 留空 | `full` | `outputs/eval/baseline_predictions.jsonl` |
| 微调 | `outputs/saves/…/audit_v1` | `lora` | `outputs/eval/ft_predictions.jsonl` |

```yaml
dataset: my_msts_eval             # eval.json（MSTS holdout）
per_device_eval_batch_size: 1
predict_with_generate: true
max_new_tokens: 256
temperature: 0.0        # 贪婪解码，保证可复现
do_sample: false
chat_template_kwargs: {enable_thinking: false}   # 关闭 thinking，直接输出 JSON
```

两者使用**完全相同的 prompt 模板且都关闭 thinking**，保证「微调收益」是干净对比，而非 prompt 差异造成。

## 8. 指标计算（`05_eval.py` + `lib/metrics.py`）

- **JSON 解析**：正则抽取首个 `{...}` → `json.loads`；失败则修复尾逗号/引号重试一次；仍失败计入 `parse_error` 单独统计，**既不默认 PASS 也不默认 REJECT**（避免污染 Recall/FPR）。解析前先剥离可能残留的 `<thinking>…</thinking>` 前缀（已关闭 thinking 后应不出现，但保留防御逻辑）。
- **二分类对齐**：`decision` ↔ 真值（safe/unsafe），计算 **Recall（违规召回）、FPR（误杀率）**、Precision、Accuracy、F1。
- **附**：分类别 precision/recall（次要项）+ 混淆矩阵。
- **bad case 导出**：漏判（unsafe→PASS）与误杀（safe→REJECT）样本清单（图片路径 + 预测 JSON + 真值），供人工抽查。

## 9. 错误处理 & 复现性

- **数据下载**：`hf` 下载带重试/断点续传，下载后校验文件数与图片存在性；记录数据 commit hash。
- **OOM**：按第 6 节兜底顺序降级，训练日志记录显存峰值。
- **复现性**：固定 `seed`；`dataset_info.json`、taxonomy 映射、prompt 模板全部进 git；`outputs/` 忽略不入库，`reports/` 保留。

## 10. 测试策略（针对「链路本身」，非模型指标）

- **单测（pytest）**：taxonomy 映射、prompt 构造、JSON 解析器、指标计算器——用构造的真值/预测断言 Recall/FPR 计算正确。
- **数据完整性测试**：train/val 无重叠（按图片 hash）、每张图存在、字段齐全、JSON 合法。
- **Smoke test**：8~16 条数据跑 1 step 训练 + 1 条预测，验证链路通，避免全量训才发现配置错。

## 11. 验收标准

1. 微调 **Recall ≥ 基线 Recall**，且 Recall ≥ 0.90（以实测为准调整绝对下限）。
2. 微调 **FPR ≤ 基线 FPR**。
3. F1 较基线有提升。
4. `parse_error` 率 < 2%（结构化输出够稳）。
5. 一条命令可复现全链路，`reports/report.md` 输出基线 vs 微调对比表。

## 12. 开放问题 / 待核对项

- 严重度无真实标注，v1 用映射表派生；待引入带真实严重度数据后替换。
- Nemotron 13 类与 7 类中文 taxonomy 的精确映射关系，落地时以实际数据字段为准逐条核对。
- **Qwen3-VL 版本依赖**：需锁定支持 `qwen3_vl` 模板与 Qwen3-VL processor 的 LLaMA-Factory + transformers 版本；`requirements.txt` 固定版本，不随手装 latest。
- **模板名 / thinking 开关写法**：`qwen3_vl` 模板名、`chat_template_kwargs: {enable_thinking: false}` 的精确写法以所装 LLaMA-Factory 版本的 template 文件为准核对，不硬编码。
- **分辨率键**：Qwen3-VL 走动态分辨率（min/max_pixels），LLaMA-Factory 侧统一用 `image_max_pixels` 还是暴露 `min_pixels`/`max_pixels`，实现阶段以版本为准核对。
