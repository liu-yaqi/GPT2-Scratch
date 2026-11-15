# GPT-2 124M 复现（FineWeb-Edu + SwiGLU + RoPE）

本项目受 Andrej Karpathy 的 nanoGPT 视频 [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) 启发，从零训练一个 GPT-2 级语言模型。

与原始 GPT-2 124M 的主要差异在于：

- **MLP 替换为 SwiGLU**（`d_ff` 按 2/3 缩放为 2048，保持 FFN 参数量与标准 MLP 相当）
- **位置编码替换为 RoPE**（移除绝对位置嵌入 `wpe`）
- **LayerNorm 替换为 RMSNorm**
- **未使用 weight tying**（`lm_head` 与 `token_embedding` 参数独立），使得模型实际参数量为 **162M**

训练数据为 FineWeb-Edu。训练 **4.45B tokens**（约 272k 步）后，HellaSwag **`acc_norm` 达到0.3048，稳定在0.30之上**，超过 GPT-2 124M 官方基准（`acc_norm` = 0.2945）。在 4.45B tokens 时 `acc_norm` 仍处于上升趋势，继续训练性能仍会提升。

<img src="results/acc_result.png" width="60%">



## 数据

### 训练 / 验证数据

FineWeb-Edu 数据集，使用 GPT-2 tiktoken 分词，由 Andrej Karpathy 预处理并托管在 [karpathy/fineweb-edu-100B-gpt2-token-shards](https://huggingface.co/datasets/karpathy/fineweb-edu-100B-gpt2-token-shards)。

- 每个 shard 为 `.bin` 格式：`256 × int32 header` + `N × uint16 token`
- 单个 shard 约 **191 MiB**，包含约 **1 亿 tokens**
- 训练集使用 `edu_fineweb_train_*.bin` 分片，验证集使用 `edu_fineweb_val_000000.bin`（约 1 亿 tokens）

可以先下载少量 shard 跑通流程，再按需扩展。使用 `edu_fineweb_wget.sh` 批量下载：

```bash
bash edu_fineweb_wget.sh
```

### 评测基准

模型训练完成后，用以下两套独立数据衡量性能：

| 测试项 | 数据集 | 规模 | 指标 | 参考基线 |
|:---|:---|:---|:---|:---|
| **训练内验证** | `edu_fineweb_val_000000.bin` | ~100M tokens | `valid_loss` / `valid_ppl` | — |
| **常识推理基准** | [`Rowan/hellaswag`](https://huggingface.co/datasets/Rowan/hellaswag)（validation 划分） | 10,042 条 | `acc` / `acc_norm` | GPT-2 124M `acc_norm` = **0.2945** |
| **定性生成** | 自选文章开头 prompt | 不适用 | 人工判读 | — |

其中 HellaSwag 采用 **Completion 风格**评估：`evaluate_hellaswag` 函数遍历全部 10,042 条数据，按候选结尾的总损失（`sum_loss`）和平均损失（`avg_loss`）分别判定，得到 `acc` 与 `acc_norm` 两个指标。


## Flash Attention / torch.compile 优化对比

Flash Attention 由 Triton 语言手写实现，其自定义 `autograd.Function` 与 `torch.compile` 的图追踪机制存在冲突（`torch.compile` 无法正确推断自定义算子的张量形状），**二者不能同时启用**。

单独使用 Flash Attention 相比原始实现提速 **1.40×**，使用 `torch.compile` 提速 **2.06×**，因此实际训练选择 `torch.compile`。

| 配置 | 100 step 耗时 | 相对原始 | 相对 compile | 305k 步预计 |
|:---|:---|:---|:---|:---|
| **① 原始**（无加速） | **58.8 秒** | 1.00×（基准） | −51.5% | ~49.8 小时 |
| **② `torch.compile`** | **28.5 秒** | **2.06× 快** | 1.00×（最快） | **~24.2 小时** |
| **③ FlashAttention**（Triton） | **42.1 秒** | **1.40× 快** | −47.7% | ~35.7 小时 |


## 训练

模型与训练参数配置见 `run.sh`。

```bash
bash run.sh
```


## 训练结果

`batch_size = 16`，`context_length = 1024`，最终训练 **272,000 步**（**4.45B tokens**），4090-48G训练~22h。HellaSwag `acc_norm` 已**达到0.3048**，稳定在 **0.30之上** ，超过 GPT-2 124M 官方结果（0.2945）。

<img src="results/image.png">
