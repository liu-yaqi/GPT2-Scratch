"""
HellaSwag 完整评估脚本

数据下载：
    cd /root/autodl-tmp/GPT2/data
    wget http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/hellaswag.zip
    unzip hellaswag.zip

用法：
    # 1. 单独验证：用官方 GPT-2 跑一次
    python hellaswag_eval.py

    # 2. 训练脚本中导入
    from hellaswag_eval import HellaSwagEvalSet, evaluate_hellaswag, plot_hellaswag_curve
"""

import os
import torch
import torch.nn.functional as F
import tiktoken
from datasets import load_dataset, load_from_disk


# ============================================================
# 0. 路径配置
# ============================================================
DATA_DIR   = "data"
JSONL_PATH = os.path.join(DATA_DIR, "hellaswag/hellaswag.jsonl")
ARROW_DIR  = os.path.join(DATA_DIR, "hellaswag_arrow")
CACHE_PATH = os.path.join(DATA_DIR, "hellaswag_val_cache.pt")


# ============================================================
# 1. 数据加载与预处理
# ============================================================
def _load_hellaswag():
    if os.path.exists(JSONL_PATH):
        print(f"[HellaSwag] Loading JSONL: {JSONL_PATH}")
        return load_dataset("json", data_files=JSONL_PATH, split="train")
    if os.path.exists(ARROW_DIR):
        print(f"[HellaSwag] Loading Arrow: {ARROW_DIR}")
        return load_from_disk(ARROW_DIR)
    raise FileNotFoundError(
        f"找不到 HellaSwag 数据：{JSONL_PATH} / {ARROW_DIR}\n"
        f"下载：wget http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/hellaswag.zip"
    )


def _get(ex, *names):
    for n in names:
        if n in ex:
            return ex[n]
    raise KeyError(f"字段都不存在: {names}, 实际字段: {list(ex.keys())}")


def prepare_hellaswag_cache(cache_path=CACHE_PATH,
                            max_length=2048,
                            force_rebuild=False):
    """
    返回 (tokens, masks, labels)：
        tokens: list[ list[Tensor(L_i)] x 4 ]
        masks:  list[ list[Tensor(L_i)] x 4 ]
        labels: list[int]
    """
    if os.path.exists(cache_path) and not force_rebuild:
        print(f"[HellaSwag] Loading cache from {cache_path}")
        obj = torch.load(cache_path, map_location="cpu")
        return obj["tokens"], obj["masks"], obj["labels"]

    print("[HellaSwag] Building cache (one-time tokenize)...")
    ds = _load_hellaswag()
    enc = tiktoken.get_encoding("gpt2")

    all_tokens, all_masks, all_labels = [], [], []

    for ex in ds:
        ctx     = _get(ex, "ctx", "query")
        endings = _get(ex, "endings", "choices")
        label   = int(_get(ex, "label", "gold"))

        ctx_tokens = enc.encode_ordinary(ctx)

        tokens_4, masks_4 = [], []
        for ending in endings:
            ending_tokens = enc.encode_ordinary(ending)
            full    = (ctx_tokens + ending_tokens)[:max_length]
            ctx_len = min(len(ctx_tokens), len(full))
            mask = [0] * ctx_len + [1] * (len(full) - ctx_len)

            tokens_4.append(torch.tensor(full, dtype=torch.long))
            masks_4.append(torch.tensor(mask, dtype=torch.long))

        all_tokens.append(tokens_4)
        all_masks.append(masks_4)
        all_labels.append(label)

    torch.save({"tokens": all_tokens, "masks": all_masks, "labels": all_labels},
               cache_path)
    print(f"[HellaSwag] Saved cache to {cache_path} ({len(all_labels)} examples)")
    return all_tokens, all_masks, all_labels


class HellaSwagEvalSet:
    def __init__(self):
        tokens, masks, labels = prepare_hellaswag_cache()
        assert len(tokens) == len(masks) == len(labels)
        self.tokens = tokens
        self.masks  = masks
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.tokens[idx], self.masks[idx], self.labels[idx]


# ============================================================
# 2. 兼容不同模型的 logits 接口
# ============================================================
def _get_logits(model, input_ids):
    out = model(input_ids)
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, tuple):
        return out[0]
    return out


# ============================================================
# 3. 评估：Completion-only loss（acc + acc_norm，对齐 GPT-2 / llama.cpp）
# ============================================================
@torch.no_grad()
def evaluate_hellaswag(model, eval_set, device,
                       batch_examples=8, pad_id=50256):
    """
    返回:
        (acc, acc_norm)
        acc      : 按 completion 区域「总损失」最小判定 → 与 GPT-2 论文 acc 一致
        acc_norm : 按 completion 区域「平均损失」最小判定 → 与 GPT-2 论文 acc_norm 一致
    """
    was_training = model.training
    model.eval()

    correct_raw  = 0
    correct_norm = 0
    total        = len(eval_set)
    n_empty_warn = 0

    for i in range(0, total, batch_examples):
        batch = [eval_set[j] for j in range(i, min(i + batch_examples, total))]

        # ✅ t.size(0)，不是 t.size(1)
        max_len = max(t.size(0) for t4, _, _ in batch for t in t4)
        B = len(batch) * 4
        tokens_all = torch.full((B, max_len), pad_id, dtype=torch.long)
        masks_all  = torch.zeros((B, max_len), dtype=torch.long)

        for j, (tokens_4, masks_4, _) in enumerate(batch):
            for k in range(4):
                L = tokens_4[k].size(0)
                tokens_all[j * 4 + k, :L] = tokens_4[k]
                masks_all[j * 4 + k, :L]  = masks_4[k]

        tokens_all = tokens_all.to(device)
        masks_all  = masks_all.to(device)

        logits = _get_logits(model, tokens_all)   # (B, L, V)

        shift_logits = logits[..., :-1, :].contiguous()
        shift_tokens = tokens_all[..., 1:].contiguous()
        shift_mask   = masks_all[..., 1:].contiguous()

        flat_logits = shift_logits.view(-1, shift_logits.size(-1))
        flat_tokens = shift_tokens.view(-1)
        shift_losses = F.cross_entropy(
            flat_logits, flat_tokens, reduction="none"
        ).view(B, -1)

        masked_losses = shift_losses * shift_mask
        sum_losses = masked_losses.sum(dim=1)
        denom      = shift_mask.sum(dim=1)
        n_empty_warn += int((denom == 0).sum().item())
        avg_losses = sum_losses / denom.clamp(min=1)

        for j, (_, _, label) in enumerate(batch):
            idx = slice(j * 4, (j + 1) * 4)
            correct_raw  += int(sum_losses[idx].argmin().item() == label)
            correct_norm += int(avg_losses[idx].argmin().item() == label)

    if n_empty_warn > 0:
        print(f"[HellaSwag][warn] {n_empty_warn} 条候选 completion 为空，可能影响 acc_norm")

    if was_training:
        model.train()
    return correct_raw / total, correct_norm / total


# ============================================================
# 独立运行：用官方 GPT-2 验证
# ============================================================
if __name__ == "__main__":
    from transformers import GPT2LMHeadModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_set = HellaSwagEvalSet()

    print("[HellaSwag] Loading official gpt2...")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)

    acc, acc_norm = evaluate_hellaswag(model, eval_set, device)
    print(f"\n=== Official GPT-2 on HellaSwag ===")
    print(f"acc      = {acc:.4f}")
    print(f"acc_norm = {acc_norm:.4f}")