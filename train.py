import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from basic_module import CrossEntropy, TransformerLM
from data.edu_fineweb_dataset import ShardedBinDataset as Dataset
from optimizer import SimpleAdamW, gradient_clipping, get_lr_cosine_schedule
from utils import get_log_and_output_dir, set_seed

from eval.hellaswag import HellaSwagEvalSet, evaluate_hellaswag
# from eval.tinystory_gen import StoryGenerator

torch.set_float32_matmul_precision("high") # fp32乘法加速

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TransformerLM with memmap token data.")

    # Data
    parser.add_argument("--train-data-path", 
                        type=str,
                        default="data/train.bin")
    parser.add_argument("--valid-data-path", 
                        type=str,
                        default="data/valid.bin")    
    parser.add_argument(
        "--data-dtype",
        type=str,
        default="uint32",
        choices=["uint16", "uint32", "int64"],
        help="dtype used by token binary files.",
    )

    # Model
    parser.add_argument("--vocab-size", type=int, default=50257)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=16)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--theta-base", type=float, default=10000.0)
    parser.add_argument("--rms-eps", type=float, default=1e-8)
    parser.add_argument("--flash-attn", action="store_true")

    # Optimizer and schedule
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--min-learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--cosine-cycle-steps", type=int, default=20000) # total
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    # Loop
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--train-steps", type=int, default=20000)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-steps", type=int, default=50)   
    parser.add_argument("--eval-gen-interval", type=int, default=2000)
    parser.add_argument("--log-interval", type=int, default=100)

    # Runtime and output
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=str, default="logs")
    parser.add_argument("--run-name", type=str, default="run")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="cs336-basics")

    # 
    # parser.add_argument("--gen-prompt", type=str, default="last year, i went to a ")

    # 
    parser.add_argument(
        "--resume-from", type=str, default=None,
        help="Path to checkpoint to resume from. If None, auto-load <run_dir>/last.pt when it exists.",
    )

    return parser.parse_args()


def _dtype_from_string(dtype_name: str) -> np.dtype:
    dtype_map = {
        "uint16": np.uint16,
        "uint32": np.uint32,
        "int64": np.int64,
    }
    return dtype_map[dtype_name]


def _global_parameter_norm(model: torch.nn.Module) -> float:
    total_sq = 0.0
    for param in model.parameters():
        total_sq += float(param.detach().pow(2).sum().item())
    return float(total_sq**0.5)


def _global_gradient_norm(model: torch.nn.Module) -> float:
    total_sq = 0.0
    for param in model.parameters():
        if param.grad is None:
            continue
        total_sq += float(param.grad.detach().pow(2).sum().item())
    return float(total_sq**0.5)


@torch.no_grad()
def _loss_to_perplexity(loss_value: float) -> float:
    # Clamp exponent input to keep perplexity finite for unstable runs.
    return float(math.exp(min(loss_value, 20.0)))


def _unwrap(m): 
    return m._orig_mod if hasattr(m, "_orig_mod") else m


def infinite_loader(loader):
    """
    把有限 DataLoader 变成无限流，并在每个 batch 上附带 epoch 编号。
    yield: (x, y), epoch, step_in_epoch
    """
    epoch = 0
    while True:
        for step_in_epoch, batch in enumerate(loader):   # 每个 epoch 自动重建迭代器
            yield batch, epoch, step_in_epoch
        epoch += 1


def evaluate(
    model: TransformerLM,
    loss_fn: CrossEntropy,
    val_loader: DataLoader,
    device: str,
    eval_steps: int,
) -> float:
    model.eval()
    losses: list[float] = []
    val_iter = infinite_loader(val_loader)      
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16), torch.no_grad():
        for step in range(eval_steps):
            (x, y), _, _ = next(val_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            losses.append(float(loss.item()))
    model.train()
    return float(sum(losses) / max(1, len(losses)))


def save_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    train_loss: float,
    valid_loss: float,
    best_valid: float,
    config: dict[str, Any],
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model_state_dict": _unwrap(model).state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "best_valid": best_valid,
            "config": config,
        },
        checkpoint_path,
    )


def main() -> None:
    args = parse_args()
    print(args)

    set_seed(args.seed)

    log, output_dir = get_log_and_output_dir(args.checkpoint_dir, args.run_name)
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    config = vars(args).copy()
    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # train data
    dtype = _dtype_from_string(args.data_dtype)
    train_data_path = os.path.join(args.train_data_path, "edu_fineweb_train_*.bin")
    valid_data_path = os.path.join(args.valid_data_path, "edu_fineweb_val_*.bin")
    train_dataset = Dataset(train_data_path, context_length=args.context_length)
    valid_dataset = Dataset(valid_data_path, context_length=args.context_length)
    log(f"train dataset: {len(train_dataset)} samples, valid dataset: {len(valid_dataset)} samples")

    train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,  # 随机打乱样本顺序
            num_workers=args.num_workers,  # 多进程预取
            pin_memory=True,  # 加速 CPU -> GPU 拷贝
            drop_last=True, # 丢弃最后一个不完整的 batch，保证所有 rank 每一步的 batch 形状一致
            persistent_workers=(args.num_workers > 0),   # 只有 num_workers>0 才能开
            prefetch_factor=2 if args.num_workers > 0 else None,
        )
    train_iter = infinite_loader(train_loader)
    val_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=args.num_workers, 
        pin_memory=True,  
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    # test data
    test_dataset = HellaSwagEvalSet()
    # generator = StoryGenerator(device=args.device)   # 只传你真正需要的

    # 初始化model optimizer
    model = TransformerLM(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        max_seq_len=args.max_seq_len,
        theta_base=args.theta_base,
        eps=args.rms_eps,
        flash_attn=args.flash_attn,
    ).to(args.device)
    model = torch.compile(model, dynamic=True)
    log("use compile() to accelerate model forward/backward")

    n_params = sum(p.numel() for p in model.parameters())
    log(f"Model parameters: {n_params:,} ({n_params/1e6:.2f}M)")
    n_params -= model.token_embeddings.weight.numel()   # 减去位置嵌入
    log(f"Model parameters (excl. wte): {n_params:,} ({n_params/1e6:.2f}M)")
    
    # optimizer = SimpleAdamW(
    #     model.parameters(),
    #     lr=args.learning_rate,
    #     betas=(args.beta1, args.beta2),
    #     eps=args.adam_eps,
    #     weight_decay=args.weight_decay,
    # )
    optimizer= torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )

    loss_fn = CrossEntropy()

    wandb_run = None
    if args.use_wandb:
        try:
            import wandb
            wandb_run = wandb.init(project=args.wandb_project, 
                                   name=args.run_name, 
                                   config=config)
        except Exception as exc:
            print(f"[warn] wandb disabled: {exc}")

    # ==================== Resume 逻辑 ====================
    start_step = 1
    best_valid = math.inf

    resume_path = Path(args.resume_from) if args.resume_from else run_dir / "last.pt"
    if resume_path.exists():
        log(f"[resume] loading checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location=args.device, weights_only=False)

        _unwrap(model).load_state_dict(ckpt["model_state_dict"])

        optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        start_step = ckpt["step"] + 1
        best_valid = ckpt.get("best_valid", ckpt.get("valid_loss", math.inf))

        old_cfg = ckpt.get("config", {})
        for k in ("vocab_size", "d_model", "num_heads", "num_layers",
                  "max_seq_len", "context_length", "batch_size"):
            old_v, new_v = old_cfg.get(k), getattr(args, k, None)
            if old_v is not None and old_v != new_v:
                log(f"[resume][warn] '{k}' changed: {old_v} -> {new_v}")

        log(f"[resume] OK: start_step={start_step}, best_valid={best_valid:.4f}")

        if start_step > args.train_steps:
            log(f"[resume] start_step={start_step} > train_steps={args.train_steps}, nothing to do.")
            if wandb_run is not None:
                wandb_run.finish()
            return
    else:
        log(f"[resume] no checkpoint at {resume_path}, training from scratch")
    # ==================== Resume 结束 ====================

    for step in range(start_step, args.train_steps + 1):

        lr = get_lr_cosine_schedule(
            it=step,
            max_learning_rate=args.learning_rate,
            min_learning_rate=args.min_learning_rate,
            warmup_iters=args.warmup_steps,
            cosine_cycle_iters=args.cosine_cycle_steps,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        (x, y), epoch, _ = next(train_iter)
        x = x.to(args.device, non_blocking=True) 
        y = y.to(args.device, non_blocking=True) 
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = loss_fn(logits, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # grad_norm = gradient_clipping(model.parameters(), args.max_grad_norm)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm))

        optimizer.step()

        train_loss = float(loss.item())

        if step % args.log_interval == 0:
            # param_norm = _global_parameter_norm(model)
            log(
                "step="
                f"{step} "
                f"epoch={epoch} "
                f"train_loss={train_loss:.4f} "
                f"lr={lr:.6e} "
                f"grad_norm={grad_norm:.4f} "
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "step": step,
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "lr": lr,
                        "grad_norm": grad_norm
                    }
                )

        if step % args.eval_interval == 0 or step == args.train_steps:
            valid_loss = evaluate(
                model=model,
                loss_fn=loss_fn,
                val_loader=val_loader,
                device=args.device,
                eval_steps=args.eval_steps,
            )
            valid_perplexity = _loss_to_perplexity(valid_loss)
            log(f"[eval] step={step} valid_loss={valid_loss:.4f} valid_ppl={valid_perplexity:.4f}")
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "step": step,
                        "valid_loss": valid_loss,
                        "valid_perplexity": valid_perplexity,
                    }
                )

            if valid_loss < best_valid:
                best_valid = valid_loss
                save_checkpoint(
                    checkpoint_path=run_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    step=step,
                    train_loss=train_loss,
                    valid_loss=valid_loss,
                    best_valid=best_valid,
                    config=config,
                )

        if step % (4 * args.eval_interval) == 0 or step == args.train_steps:
            save_checkpoint(
                    checkpoint_path=run_dir / "last.pt",
                    model=model,
                    optimizer=optimizer,
                    step=step,
                    train_loss=train_loss,
                    valid_loss=valid_loss,
                    best_valid=best_valid,
                    config=config,
                )
        
        if step % args.eval_gen_interval == 0 or step == args.train_steps:
            tokens_seen = step * args.batch_size * args.context_length
            log(f"[generation] step={step}")
            # story = generator.generate(_unwrap(model), prompt=args.gen_prompt)
            # log(f"[generation] prompt: {args.gen_prompt}")
            # log("[generation] story:")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                acc, acc_norm = evaluate_hellaswag(
                        model, eval_set=test_dataset, device=args.device, batch_examples=8,
                    )
            log(f"\n=== HellaSwag ===")
            log(f"step={step}epoch={epoch}")
            log(f"tokens={tokens_seen/1e9:.3f}B")
            log(f"acc      = {acc:.4f}")
            log(f"acc_norm = {acc_norm:.4f}")
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "step": step,
                        "hellaswag_acc": acc,
                        "hellaswag_acc_norm": acc_norm,
                    }
                )

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
