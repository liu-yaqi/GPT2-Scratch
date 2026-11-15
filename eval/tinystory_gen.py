import argparse
from typing import Optional

import torch

from basic_module import generate_tokens
from tokenizer.tokenizer import Tokenizer


class StoryGenerator:
    """封装 tokenizer 加载 + 文本生成逻辑。"""

    def __init__(
        self,
        tokenizer_vocab_path: str = "data/tinystories_vocab_50257.txt",
        tokenizer_merges_path: str = "data/tinystories_merges_50257.txt",
        special_tokens: Optional[list[str]] = None,
        device: Optional[str] = None,
        max_new_tokens: int = 500,
        temperature: float = 1.0,
        top_p: float = 0.9,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        # 延迟到实例化时才加载 tokenizer（避免 import 时就依赖数据文件）
        self.tokenizer = Tokenizer.from_files(
            vocab_filepath=tokenizer_vocab_path,
            merges_filepath=tokenizer_merges_path,
            special_tokens=special_tokens or ["<|endoftext|>"],
        )

        # 缓存 end token id，避免每次生成都重复 encode
        eos_ids = self.tokenizer.encode("<|endoftext|>")
        # tokenizer.encode 通常返回 list[int]；generate_tokens 一般期望 int，取首个
        if isinstance(eos_ids, list):
            if not eos_ids:
                raise ValueError("tokenizer 无法编码 '<|endoftext|>'，请检查 special_tokens 配置")
            self.end_token_id = eos_ids[0]
        else:
            self.end_token_id = eos_ids

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "StoryGenerator":
        """从 argparse.Namespace 构造，便于直接在 main() 里复用。"""
        return cls(
            tokenizer_vocab_path=args.tokenizer_vocab_path,
            tokenizer_merges_path=args.tokenizer_merges_path,
            device=args.device,
            max_new_tokens=args.gen_max_new_tokens,
            temperature=args.gen_temperature,
            top_p=args.gen_top_p,
        )

    def generate(
        self,
        model: torch.nn.Module,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> Optional[str]:
        """给定 prompt 生成文本；prompt 为空时返回 None。"""
        prompt_token_ids = self.tokenizer.encode(prompt)
        if not prompt_token_ids:
            print("[generation] skipped: encoded prompt is empty")
            return None

        generated_ids = generate_tokens(
            model=model,
            prompt_token_ids=prompt_token_ids,
            max_new_tokens=self.max_new_tokens if max_new_tokens is None else max_new_tokens,
            temperature=self.temperature if temperature is None else temperature,
            top_p=self.top_p if top_p is None else top_p,
            end_token_id=self.end_token_id,
            device=self.device,
        )
        return self.tokenizer.decode(generated_ids)