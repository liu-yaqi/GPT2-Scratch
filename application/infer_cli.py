import argparse
import sys
import torch
import tiktoken

from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from basic_module import TransformerLM, generate_tokens

def load_model(ckpt_path, device="cuda"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = TransformerLM(
        vocab_size=cfg["vocab_size"], d_model=cfg["d_model"],
        num_heads=cfg["num_heads"], d_ff=cfg["d_ff"],
        num_layers=cfg["num_layers"], max_seq_len=cfg["max_seq_len"],
        theta_base=cfg["theta_base"], eps=cfg["rms_eps"],
        flash_attn=cfg["flash_attn"],
    )
    sd = {k.replace("_orig_mod.", "", 1): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(sd)
    return model.to(device).eval(), ckpt.get("step", -1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, step = load_model(args.ckpt, device)
    enc = tiktoken.get_encoding("gpt2")
    print(f"[model] step={step}, device={device}")
    print(f"[prompt] {args.prompt!r}")

    ids = enc.encode_ordinary(args.prompt)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device=="cuda"):
        out_ids = generate_tokens(model, ids, max_new_tokens=args.max_new_tokens,
                                  temperature=args.temperature, top_p=args.top_p, device=device)
    print("\n[completion]")
    print(enc.decode(out_ids)[len(args.prompt):])

if __name__ == "__main__":
    main()