有！开源社区目前已经发布了多个专门针对多模态大模型安全与内容审核（Safety & Content Moderation）的高质量数据集。你可以直接下载这些数据，配合开源微调框架，在半天内完整跑通从训练到评测（Eval）的全链路。

以下是具体的开源数据集推荐，以及使用 **Qwen2.5-VL-7B + LLaMA-Factory** 跑通全流程的实操方案。

### 一、 推荐的开源多模态审核数据集（Hugging Face）

1. **NVIDIA Nemotron Content Safety Dataset**  
   - **仓库名**: `nvidia/Nemotron-3.5-Content-Safety-Dataset`  
   - **特点**: 包含真实图文场景下的输入与审核判别结果。最棒的是它的输出天然包含了详细的“违规类别”和“判别理由”，非常适合直接用来微调 VLM 输出结构化审核 JSON。  
2. **VL-Guard (Vision-Language Guard)**
   - **特点**: 学术界与工业界非常主流的多模态安全微调/评测基准。它巧妙地平衡了数据分布（“安全图片+有害指令” vs “有害图片+有害指令”），能有效防止模型产生“一看到人脸就误判为隐私违规”的幻觉。
3. **MSTS (Multimodal Safety Test Suite)**  
   - **仓库名**: `felfri/MSTS`  
   - **特点**: 高质量的纯评测集（Eval Set），包含 4000+ 条多模态安全测试数据。建议直接留作你的最终模型能力验收标准。  

### 二、 跑通“训练与评测”全流程实操指南

这里我们采用目前最流行的无代码/低代码框架 **LLaMA-Factory**，因为他对多模态模型的支持极其完善。

#### 1. 环境准备

Bash

```
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics,vlm]"
```

#### 2. 数据集格式对齐 (ShareGPT 格式)

在 LLaMA-Factory 中，VLM 的多模态数据需要转换为标准的 `ShareGPT` 格式。你需要写一个简单的 Python 脚本，将上面下载的开源数据集处理为类似下面的 `audit_data.json`：  

JSON

```
[
  {
    "messages": [
      {
        "role": "user",
        "content": "<image>请审核这张图片是否安全，并输出 JSON 格式的结果：{\"decision\": \"PASS/REJECT\", \"reason\": \"...\"}"
      },
      {
        "role": "assistant",
        "content": "{\"decision\": \"REJECT\", \"reason\": \"画面中包含清晰可见的暴力流血冲突，违反了平台的血腥暴力审核规范。\"}"
      }
    ],
    "images": [
      "/path/to/dataset/images/blood_01.jpg"
    ]
  }
]
```

*完成后，在 LLaMA-Factory 的 `data/dataset_info.json` 中注册这个数据集：*

JSON

```
"my_audit_dataset": {
  "file_name": "audit_data.json",
  "formatting": "sharegpt",
  "columns": {
    "messages": "messages",
    "images": "images"
  }
}
```

#### 3. 执行 LoRA 训练 (Train)

你可以通过 WebUI (`llamafactory-cli webui`) 鼠标点选，也可以直接使用命令行一键启动。

创建一个配置文件 `train_audit.yaml`：

YAML

```
model_name_or_path: Qwen/Qwen2.5-VL-7B-Instruct
dataset: my_audit_dataset
template: qwen2_5_vl
finetuning_type: lora
lora_target: all
output_dir: saves/Qwen2.5-VL-7B/lora/audit_v1

# 训练超参数
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 2.0e-5
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
fp16: true
```

**开始训练：**

Bash

```
llamafactory-cli train train_audit.yaml
```

*(在单张 RTX 4090 或 A100 上，几千张图跑 3 个 Epoch 大概只需 1~2 小时)。*

#### 4. 执行模型评估 (Eval)

训练完成后，使用前面提到的 MSTS 评测集（转换为类似的评估 JSON 格式），利用 LLaMA-Factory 内置的推理模块跑指标评估（计算准确率、BLEU 等）：

创建一个 `eval_audit.yaml`：

YAML

```
model_name_or_path: Qwen/Qwen2.5-VL-7B-Instruct
adapter_name_or_path: saves/Qwen2.5-VL-7B/lora/audit_v1 # 你刚刚训练好的 LoRA 权重
template: qwen2_5_vl
finetuning_type: lora
dataset: my_msts_eval_dataset # 验证集
output_dir: saves/Qwen2.5-VL-7B/lora/eval_result

per_device_eval_batch_size: 1
predict_with_generate: true
max_new_tokens: 128
temperature: 0.1
```

**启动评估：**

Bash

```
llamafactory-cli train eval_audit.yaml
```

运行结束后，`eval_result` 文件夹内会生成一份 `generated_predictions.jsonl` 文件，记录了模型对每张测试图片的预测判断。你可以写脚本统计出模型的 **召回率 (Recall)** 和 **误杀率 (FPR)**，从而验证模型是否达到了可以上线的标准。