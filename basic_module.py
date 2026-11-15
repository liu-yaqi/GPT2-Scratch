import math
import torch
import torch.nn as nn
from typing import Any


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    max_x = torch.max(x, dim=dim, keepdim=True).values
    x = x - max_x
    exp_x = torch.exp(x)
    sum_exp = exp_x.sum(dim=dim, keepdim=True)
    sum_exp = torch.clamp(sum_exp, min=1e-10)
    return exp_x / sum_exp


class Linear(nn.Module):
    def __init__(self, input_dim:int, output_dim:int, bias:bool=True):
        super().__init__()
        self.weight = nn.Parameter(
                nn.init.normal_(torch.empty(output_dim, input_dim), mean=0.0, std=0.02),
                requires_grad=True
            )
        if bias:
            self.bias = nn.Parameter(torch.zeros(output_dim))
        else:
            self.register_parameter("bias", None)

    def forward(self, in_features: torch.Tensor) -> torch.Tensor:
        out = in_features @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return out
    

class Embedding(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int):
        super(Embedding, self).__init__()
        # self.weight = nn.Parameter(torch.randn(vocab_size, embedding_dim)) # note: kaiming init
        self.weight = nn.Parameter(
            nn.init.trunc_normal_(torch.empty(vocab_size, embedding_dim), mean=0.0, std=0.02),
            requires_grad=True
        )


    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]
    

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super(SwiGLU, self).__init__()
        self.w1 = Linear(d_model, d_ff) # d_ff * 2
        self.out_proj = Linear(d_ff, d_model)
        self.w3 = Linear(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.w1(x)
        x2 = self.w3(x)
        return self.out_proj(silu(x1) * x2)
    

class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super(ScaledDotProductAttention, self).__init__()

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        d_k = Q.size()[-1]
        scores = (Q @ K.transpose(-2, -1)) * (d_k**(-0.5))
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attention_weights = torch.softmax(scores, dim=-1)
        output = attention_weights @ V
        return output
    


# class RoPE(nn.Module):
#     def __init__(self, d_model: int, max_seq_len: int = 2048, theta_base: float = 10000.0):
#         super(RoPE, self).__init__()
#         self.d_model = d_model
#         self.max_seq_len = max_seq_len

#         position = torch.arange(0, max_seq_len).unsqueeze(1)
#         div_term = torch.exp(torch.arange(0, d_model, 2) * -(torch.log(torch.tensor(theta_base)) / d_model))

#         freq_cis = torch.polar(torch.ones(max_seq_len, d_model // 2), position * div_term) # shape: (max_seq_len, d_model/2)
#         self.register_buffer('freq_cis', freq_cis)

#     def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
#         x_cmp = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
#         pe = self.freq_cis[token_positions, :]
#         x_rotated = torch.view_as_real(x_cmp * pe).flatten(-2)
#         return x_rotated


class RoPE(nn.Module):
    """
    不使用view_as_complex，使用 cos/sin缓存
    """

    def __init__(self, d_model: int, max_seq_len: int = 2048, theta_base: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # inv_freq[i] = 1 / theta_base^(2i/d)，i = 0..d/2-1
        # 与 torch.exp(arange(0,d,2) * -(torch.log(torch.tensor(theta_base)) / d_model)) 等价
        inv_freq = 1.0 / (theta_base ** (torch.arange(0, d_model, 2).float() / d_model))

        position = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)  # (T, 1)
        freqs = position * inv_freq.unsqueeze(0)                                 # (T, d/2)

        # 存 cos/sin，fp32 精度，不参与训练（persistent=False 不会进 state_dict）
        self.register_buffer("cos_cache", torch.cos(freqs), persistent=False)
        self.register_buffer("sin_cache", torch.sin(freqs), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos = self.cos_cache[token_positions].to(x.dtype)   # (T, d/2)
        sin = self.sin_cache[token_positions].to(x.dtype)   # (T, d/2)

        while cos.ndim < x.ndim:
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)

        # 拆实部/虚部（相邻配对）
        x1 = x[..., ::2]    # 实部 (..., T, d/2)
        x2 = x[..., 1::2]   # 虚部 (..., T, d/2)

        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos

        return torch.stack([out1, out2], dim=-1).flatten(-2)


class MultiHeadSelfAttentionRoPE(nn.Module):
    def __init__(self, 
                 d_model: int, 
                 num_heads: int,
                 max_seq_len: int = 2048, 
                 theta_base: float = 10000.0,
                 is_RoPE: bool = True,
                 flash_attn: bool = False
                ):
        super(MultiHeadSelfAttentionRoPE, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.is_RoPE = is_RoPE
        self.flash_attention = flash_attn

        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.output_proj = Linear(d_model, d_model)

        if self.flash_attention:
            try:
                from flash_attn.flash_attention2 import FlashAttention2Triton
                self.attention = FlashAttention2Triton(causal=True)
            except ImportError:
                raise ImportError("FlashAttention is not installed. Please install it to use flash_attention.")
        else:
            # mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
            # self.register_buffer('mask', mask)
            mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
            self.register_buffer('mask', mask, persistent=False)
            self.attention = ScaledDotProductAttention()

        if self.is_RoPE:
            self.rope = RoPE(self.d_k, max_seq_len, theta_base)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        batch, n_seq, _ = x.size()
        Q = self.q_proj(x).view(batch, n_seq, self.num_heads, self.d_k).transpose(-2,-3)
        K = self.k_proj(x).view(batch, n_seq, self.num_heads, self.d_k).transpose(-2,-3)
        V = self.v_proj(x).view(batch, n_seq, self.num_heads, self.d_k).transpose(-2,-3)

        if self.is_RoPE:
            Q = self.rope(Q, token_positions)
            K = self.rope(K, token_positions)

        if self.flash_attention:
            Q_ = Q.reshape(batch * self.num_heads, n_seq, self.d_k).contiguous()
            K_ = K.reshape(batch * self.num_heads, n_seq, self.d_k).contiguous()
            V_ = V.reshape(batch * self.num_heads, n_seq, self.d_k).contiguous()

            output = self.attention(Q_, K_, V_).view(batch, self.num_heads, n_seq, self.d_k).transpose(-2,-3).contiguous().view(batch, n_seq, self.num_heads * self.d_k)
        else:
            mask = self.mask[:n_seq, :n_seq]
            output = self.attention(Q, K, V, mask).transpose(-2,-3).contiguous().view(batch, n_seq, self.num_heads * self.d_k)
            
        output = self.output_proj(output)  
        return output
    

class RmsNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-8):
        super(RmsNorm, self).__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_fp32 = x.float()
        rms = torch.rsqrt(torch.mean(x_fp32.pow(2), dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms * self.weight.float()).to(dtype)


class TransformerBlock(nn.Module):
    def __init__(self, 
                 d_model: int, 
                 num_heads: int, 
                 d_ff: int, 
                 max_seq_len: int = 2048, 
                 theta_base: float = 10000.0, 
                 eps: float = 1e-8,
                 is_RoPE: bool = True, 
                 flash_attn: bool = False
                ):
        super(TransformerBlock, self).__init__()
        self.attn = MultiHeadSelfAttentionRoPE(d_model, num_heads, max_seq_len, theta_base, is_RoPE, flash_attn)
        self.ln1 = RmsNorm(d_model, eps)
        self.ffn = SwiGLU(d_model, d_ff)
        self.ln2 = RmsNorm(d_model, eps)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        if token_positions is None:
            token_positions = torch.arange(x.size(1), device=x.device)
        x = x + self.attn(self.ln1(x), token_positions)
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    def __init__(self, 
                 vocab_size: int, 
                 d_model: int, 
                 num_heads: int, 
                 d_ff: int, 
                 num_layers: int, 
                 max_seq_len: int = 2048, 
                 theta_base: float = 10000.0, 
                 eps: float = 1e-8,
                 is_RoPE: bool = True,
                 flash_attn: bool = False,
                ):
        super(TransformerLM, self).__init__()
        self.max_seq_len = max_seq_len
        self.token_embeddings = Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, max_seq_len, theta_base, eps, is_RoPE, flash_attn)
            for _ in range(num_layers)
        ])
        self.ln_final = RmsNorm(d_model, eps)
        self.lm_head = Linear(d_model, vocab_size)

        self.apply_residual_proj_init(num_layers, std=0.02)  # 初始化残差投影层的权重

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.token_embeddings(x)
        for block in self.layers:
            x = block(x)
        x = self.ln_final(x)
        x = self.lm_head(x)
        return x

    def apply_residual_proj_init(self, n_layer, std=0.02):
        """
        把所有以 out_proj.weight 结尾的参数，重新初始化为
            std = 0.02 / sqrt(2 * n_layer)
        """
        residual_std = std / math.sqrt(2 * n_layer)
        count = 0
        for pn, p in self.named_parameters():
            if pn.endswith("out_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=residual_std)
                count += 1
        print(f"[init] rescaled {count} out_proj.weight tensors with std={residual_std:.6f}")


class CrossEntropy(nn.Module):
    def __init__(self):
        super(CrossEntropy, self).__init__()

    def forward_old(self, inputs, targets):
        # inf
        probs = softmax(inputs.float(), dim=-1)
        # print(probs)
        return torch.mean(-1.0 * torch.gather(torch.log(probs + 1e-10), dim=-1, index=targets.unsqueeze(-1)))
    
    def forward(self, inputs, targets):
        inputs = inputs.float()  # 确保 softmax 在 fp32 下计算，避免 fp16/bf16 下的数值不稳定
        logit_target = torch.gather(inputs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        max_x = inputs.max(dim=-1, keepdim=True).values
        log_sum_exp = max_x.squeeze(-1) + torch.log(torch.sum(torch.exp(inputs - max_x), dim=-1))
        return torch.mean(-1.0 * (logit_target - log_sum_exp))


class TransformerMoE(nn.Module):
    def __init__(self, d_model, d_ff, num_experts, k=2):
        super().__init__()
        self.num_experts = num_experts
        self.k = k
        
        self.experts = nn.ModuleList([SwiGLU(d_model, d_ff) for _ in range(num_experts)])
        
        self.gate = Linear(d_model, num_experts)

    def forward(self, x):
        """
        x shape: [batch_size, seq_len, d_model]
        output shape: [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model)  # [B*S, d_model]
        
        # 门控计算并选择 Top-K 专家
        gate_logits = self.gate(x_flat)  # [B*S, num_experts]
        topk_weights, topk_indices = torch.topk(gate_logits, self.k, dim=-1)
        topk_weights = softmax(topk_weights, dim=-1)  # 归一化权重
        
        # 初始化输出张量
        y_flat = torch.zeros_like(x_flat)  # [B*S, d_model]

        for expert_idx in range(self.num_experts):
            # expert_mask = (topk_indices == expert_idx).any(dim=-1)  # [B*S]
            # if not expert_mask.any():
            #     continue

            token_expert_indices = (topk_indices == expert_idx).nonzero(as_tuple=True)
            token_indices = token_expert_indices[0]  # 选中该专家的 Token 索引
            if len(token_indices) == 0:
                continue
            
            token_expert_weights = topk_weights[token_expert_indices]
            
            # 专家计算并加权累加
            expert_input = x_flat[token_indices]
            expert_output = self.experts[expert_idx](expert_input)
            y_flat[token_indices] += token_expert_weights.unsqueeze(-1) * expert_output
            
        # 恢复原始形状
        y = y_flat.view(batch_size, seq_len, d_model)
        return y


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> int:
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if not (0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0, 1]")

    if temperature == 0:
        return int(torch.argmax(logits).item())

    # probs = torch.softmax(logits / temperature, dim=-1)
    probs = softmax(logits / temperature, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Keep the smallest prefix whose cumulative mass reaches top_p.
        sorted_remove_mask = cumulative_probs > top_p
        sorted_remove_mask[..., 1:] = sorted_remove_mask[..., :-1].clone()
        sorted_remove_mask[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(sorted_remove_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        sampled_sorted_index = torch.multinomial(sorted_probs, num_samples=1)
        sampled_token = sorted_indices.gather(dim=-1, index=sampled_sorted_index)
        return int(sampled_token.item())

    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def generate_tokens(
    model: nn.Module,
    prompt_token_ids: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    end_token_id: int | None = None,
    device: str | torch.device | None = None,
) -> list[int]:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if len(prompt_token_ids) == 0:
        raise ValueError("prompt_token_ids must be non-empty")

    if device is None:
        first_param = next(model.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")

    generated = list(prompt_token_ids)
    was_training = model.training
    model.eval()

    model_max_seq_len = getattr(model, "max_seq_len", None)

    for _ in range(max_new_tokens):
        model_input = generated
        if model_max_seq_len is not None and len(model_input) > model_max_seq_len:
            model_input = model_input[-model_max_seq_len:]

        input_tensor = torch.tensor(model_input, dtype=torch.long, device=device).unsqueeze(0)
        logits = model(input_tensor)
        next_token_logits = logits[0, -1, :]
        next_token_id = _sample_next_token(next_token_logits, temperature=temperature, top_p=top_p)

        generated.append(next_token_id)
        if end_token_id is not None and next_token_id == end_token_id:
            break

    if was_training:
        model.train()

    return generated


@torch.no_grad()
def generate_with_kv_cache(
    model,  # HuggingFace 风格的模型 (支持 use_cache=True)
    prompt_token_ids: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    end_token_id: int | None = None,
    device: torch.device = torch.device("cuda"),
) -> list[int]:
    """
    手写实现，融合 vLLM 的 KV Cache 和增量解码思想。
    """
    model.eval()
    
    # ========== 1. Prefill（预填充）：处理整个 prompt ==========
    # prefill 阶段，传入整个 prompt，得到 KV Cache
    input_tensor = torch.tensor([prompt_token_ids], dtype=torch.long, device=device)
    
    # 第一次前向传播：use_cache=True 让模型返回 KV Cache
    outputs = model(input_tensor, use_cache=True, return_dict=True)
    past_key_values = outputs.past_key_values  # 这就是缓存下来的 K 和 V
    
    # 取出最后一个 token 的 logits（预测下一个词）
    logits = outputs.logits[0, -1, :]  # shape: (vocab_size,)
    
    # 采样第一个新 token
    next_token = _sample_next_token(logits, temperature, top_p)
    generated_ids = prompt_token_ids + [next_token]
    
    if end_token_id is not None and next_token == end_token_id:
        return generated_ids
    
    # ========== 2. Decode（解码）：增量生成，每次只传 1 个 token ==========
    for _ in range(max_new_tokens - 1):  # 因为已经生成了 1 个
        # 只把最新生成的 token 传给模型
        input_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
        
        outputs = model(
            input_tensor,
            past_key_values=past_key_values,  # 传入缓存
            use_cache=True,
            return_dict=True
        )
        
        # 更新缓存
        past_key_values = outputs.past_key_values
        logits = outputs.logits[0, -1, :]
        
        next_token = _sample_next_token(logits, temperature, top_p)
        generated_ids.append(next_token)
        
        if end_token_id is not None and next_token == end_token_id:
            break
    
    return generated_ids
