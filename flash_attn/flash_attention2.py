import torch
from torch import nn
import triton
import triton.language as tl


class _FlashAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, causal=False):
        # Q, K, V shape: (Batch, SeqLen, HeadDim)

        B, N_ctx, D = Q.shape
        _, N_keys, _ = K.shape

        assert Q.is_contiguous() and K.is_contiguous() and V.is_contiguous()
        # 支持 fp16 / bf16 / fp32（fp32 走 tf32 慢路径，性能差但正确）
        assert Q.dtype in (torch.float16, torch.bfloat16, torch.float32), \
            f"FlashAttention2Triton: unsupported dtype {Q.dtype}"
        assert Q.dtype == K.dtype == V.dtype, \
            f"Q/K/V dtype mismatch: {Q.dtype}, {K.dtype}, {V.dtype}"

        O = torch.empty((B, N_ctx, D), device=Q.device, dtype=Q.dtype)
        L = torch.empty((B, N_ctx), device=Q.device, dtype=torch.float32)

        stride_qb, stride_qq, stride_qd = Q.stride()
        stride_kb, stride_kk, stride_kd = K.stride()
        stride_vb, stride_vk, stride_vd = V.stride()
        stride_ob, stride_oq, stride_od = O.stride()
        stride_lb, stride_lq = L.stride()

        scale = 1.0 / (D ** 0.5)
        Q_TILE_SIZE = 32
        K_TILE_SIZE = 32
        grid = (triton.cdiv(N_ctx, Q_TILE_SIZE), B)

        flash_fwd_kernel[grid](
            Q, K, V, O, L,
            stride_qb, stride_qq, stride_qd,
            stride_kb, stride_kk, stride_kd,
            stride_vb, stride_vk, stride_vd,
            stride_ob, stride_oq, stride_od,
            stride_lb, stride_lq,
            N_CTX=N_ctx, N_KEYS=N_keys,
            scale=scale, D_HEAD=D,
            Q_TILE_SIZE=Q_TILE_SIZE, K_TILE_SIZE=K_TILE_SIZE,
            causal=causal,
            num_stages=1, 
        )

        ctx.save_for_backward(Q, K, V, O, L)
        ctx.causal = causal
        ctx.scale = scale
        return O

    @staticmethod
    def backward(ctx, dO):
        Q, K, V, O, L = ctx.saved_tensors
        causal = ctx.causal
        scale = ctx.scale

        dO = dO.contiguous()

        # D = sum(dO * O) 必须在 fp32 上算, 低精度（bf16/fp16）逐元素乘再 sum 会严重丢精度
        D = torch.sum(dO.float() * O.float(), dim=-1).contiguous()

        # dQ = torch.zeros_like(Q)
        dQ = torch.zeros(Q.shape, device=Q.device, dtype=torch.float32)  # fp32 累加缓冲区

        dK = torch.zeros_like(K)
        dV = torch.zeros_like(V)

        B, N_ctx, D_head = Q.shape
        _, N_keys, _ = K.shape

        stride_qb, stride_qq, stride_qd = Q.stride()
        stride_kb, stride_kk, stride_kd = K.stride()
        stride_vb, stride_vk, stride_vd = V.stride()

        stride_dob, stride_doq, stride_dod = dO.stride()
        stride_dqb, stride_dqq, stride_dqd = dQ.stride()
        stride_dkb, stride_dkk, stride_dkd = dK.stride()
        stride_dvb, stride_dvk, stride_dvd = dV.stride()
        stride_lb, stride_lq = L.stride()
        stride_db, stride_dq = D.stride()

        Q_TILE_SIZE = 32
        K_TILE_SIZE = 32
        grid = (triton.cdiv(N_keys, K_TILE_SIZE), B)

        flash_bwd_kernel[grid](
            Q, K, V, dO, dQ, dK, dV, L, D,
            stride_qb, stride_qq, stride_qd,
            stride_kb, stride_kk, stride_kd,
            stride_vb, stride_vk, stride_vd,
            stride_dob, stride_doq, stride_dod,
            stride_dqb, stride_dqq, stride_dqd,
            stride_dkb, stride_dkk, stride_dkd,
            stride_dvb, stride_dvk, stride_dvd,
            stride_lb, stride_lq,
            stride_db, stride_dq,
            N_CTX=N_ctx, N_KEYS=N_keys,
            scale=scale, D_HEAD=D_head,
            Q_TILE_SIZE=Q_TILE_SIZE, K_TILE_SIZE=K_TILE_SIZE,
            causal=causal,
            num_stages=1, 
        )

        return dQ.to(Q.dtype), dK, dV, None


# ==========================================
# Forward Kernel（Algorithm 1）
# ==========================================
@triton.jit
def flash_fwd_kernel(
    Q, K, V, O, L,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_CTX, N_KEYS, scale,
    D_HEAD: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    causal: tl.constexpr,
):
    q_tile_id = tl.program_id(0)
    batch_id = tl.program_id(1)

    Q_block_ptr = tl.make_block_ptr(
        base=Q + batch_id * stride_qb, shape=(N_CTX, D_HEAD), strides=(stride_qq, stride_qd),
        offsets=(q_tile_id * Q_TILE_SIZE, 0), block_shape=(Q_TILE_SIZE, D_HEAD), order=(1, 0)
    )
    K_block_ptr = tl.make_block_ptr(
        base=K + batch_id * stride_kb, shape=(N_KEYS, D_HEAD), strides=(stride_kk, stride_kd),
        offsets=(0, 0), block_shape=(K_TILE_SIZE, D_HEAD), order=(1, 0)
    )
    V_block_ptr = tl.make_block_ptr(
        base=V + batch_id * stride_vb, shape=(N_KEYS, D_HEAD), strides=(stride_vk, stride_vd),
        offsets=(0, 0), block_shape=(K_TILE_SIZE, D_HEAD), order=(1, 0)
    )
    O_block_ptr = tl.make_block_ptr(
        base=O + batch_id * stride_ob, shape=(N_CTX, D_HEAD), strides=(stride_oq, stride_od),
        offsets=(q_tile_id * Q_TILE_SIZE, 0), block_shape=(Q_TILE_SIZE, D_HEAD), order=(1, 0)
    )
    L_block_ptr = tl.make_block_ptr(
        base=L + batch_id * stride_lb, shape=(N_CTX,), strides=(stride_lq,),
        offsets=(q_tile_id * Q_TILE_SIZE,), block_shape=(Q_TILE_SIZE,), order=(0,)
    )

    O_acc = tl.zeros((Q_TILE_SIZE, D_HEAD), dtype=tl.float32)
    l_acc = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m_acc = tl.full((Q_TILE_SIZE,), float("-inf"), dtype=tl.float32)

    Q_tile = tl.load(Q_block_ptr, boundary_check=(0,), padding_option="zero")

    hi = tl.minimum(N_KEYS, (q_tile_id + 1) * Q_TILE_SIZE) if causal else N_KEYS

    for k_start in range(0, hi, K_TILE_SIZE):
        K_tile = tl.load(K_block_ptr, boundary_check=(0,), padding_option="zero")
        V_tile = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")

        S_tile = tl.dot(Q_tile, tl.trans(K_tile)) * scale

        if causal:
            q_offs = q_tile_id * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
            k_offs = k_start + tl.arange(0, K_TILE_SIZE)
            mask = q_offs[:, None] >= k_offs[None, :]
            S_tile = tl.where(mask, S_tile, float("-inf"))

        new_m = tl.maximum(m_acc, tl.max(S_tile, axis=1))
        new_m_safe = tl.where(new_m > float("-inf"), new_m, 0.0)

        P_tile = tl.math.exp(S_tile - new_m_safe[:, None])
        exp_m_diff = tl.math.exp(m_acc - new_m_safe)

        l_acc = exp_m_diff * l_acc + tl.sum(P_tile, axis=1)
        O_acc = tl.dot(P_tile.to(V_tile.dtype), V_tile) + exp_m_diff[:, None] * O_acc

        m_acc = new_m
        K_block_ptr = tl.advance(K_block_ptr, (K_TILE_SIZE, 0))
        V_block_ptr = tl.advance(V_block_ptr, (K_TILE_SIZE, 0))

    valid = l_acc > 0
    l_safe = tl.where(valid, l_acc, 1.0)
    O_store = tl.where(valid[:, None], O_acc / l_safe[:, None], 0.0)
    l_store = tl.where(valid, m_acc + tl.math.log(l_safe), 0.0)

    tl.store(O_block_ptr, O_store.to(O.dtype.element_ty), boundary_check=(0,))
    tl.store(L_block_ptr, l_store, boundary_check=(0,))


@triton.jit
def flash_bwd_kernel(
    Q, K, V, dO, dQ, dK, dV, L, D,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_dob, stride_doq, stride_dod,
    stride_dqb, stride_dqq, stride_dqd,
    stride_dkb, stride_dkk, stride_dkd,
    stride_dvb, stride_dvk, stride_dvd,
    stride_lb, stride_lq,
    stride_db, stride_dq,
    N_CTX, N_KEYS, scale,
    D_HEAD: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    causal: tl.constexpr,
):
    k_tile_id = tl.program_id(0)
    batch_id = tl.program_id(1)

    K_block_ptr = tl.make_block_ptr(
        base=K + batch_id * stride_kb, shape=(N_KEYS, D_HEAD), strides=(stride_kk, stride_kd),
        offsets=(k_tile_id * K_TILE_SIZE, 0), block_shape=(K_TILE_SIZE, D_HEAD), order=(1, 0)
    )
    V_block_ptr = tl.make_block_ptr(
        base=V + batch_id * stride_vb, shape=(N_KEYS, D_HEAD), strides=(stride_vk, stride_vd),
        offsets=(k_tile_id * K_TILE_SIZE, 0), block_shape=(K_TILE_SIZE, D_HEAD), order=(1, 0)
    )

    K_tile = tl.load(K_block_ptr, boundary_check=(0,), padding_option="zero")
    V_tile = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")

    lo = (k_tile_id * K_TILE_SIZE) // Q_TILE_SIZE * Q_TILE_SIZE if causal else 0

    Q_block_ptr = tl.make_block_ptr(
        base=Q + batch_id * stride_qb, shape=(N_CTX, D_HEAD), strides=(stride_qq, stride_qd),
        offsets=(lo, 0), block_shape=(Q_TILE_SIZE, D_HEAD), order=(1, 0)
    )
    dO_block_ptr = tl.make_block_ptr(
        base=dO + batch_id * stride_dob, shape=(N_CTX, D_HEAD), strides=(stride_doq, stride_dod),
        offsets=(lo, 0), block_shape=(Q_TILE_SIZE, D_HEAD), order=(1, 0)
    )
    L_block_ptr = tl.make_block_ptr(
        base=L + batch_id * stride_lb, shape=(N_CTX,), strides=(stride_lq,),
        offsets=(lo,), block_shape=(Q_TILE_SIZE,), order=(0,)
    )
    D_block_ptr = tl.make_block_ptr(
        base=D + batch_id * stride_db, shape=(N_CTX,), strides=(stride_dq,),
        offsets=(lo,), block_shape=(Q_TILE_SIZE,), order=(0,)
    )
    # dQ_block_ptr = tl.make_block_ptr(
    #     base=dQ + batch_id * stride_dqb, shape=(N_CTX, D_HEAD), strides=(stride_dqq, stride_dqd),
    #     offsets=(lo, 0), block_shape=(Q_TILE_SIZE, D_HEAD), order=(1, 0)
    # )

    dK_acc = tl.zeros((K_TILE_SIZE, D_HEAD), dtype=tl.float32)
    dV_acc = tl.zeros((K_TILE_SIZE, D_HEAD), dtype=tl.float32)

    for q_start in range(lo, N_CTX, Q_TILE_SIZE):
        Q_tile = tl.load(Q_block_ptr, boundary_check=(0,), padding_option="zero")
        dO_tile = tl.load(dO_block_ptr, boundary_check=(0,), padding_option="zero")
        L_tile = tl.load(L_block_ptr, boundary_check=(0,), padding_option="zero")
        D_tile = tl.load(D_block_ptr, boundary_check=(0,), padding_option="zero")

        S_tile = tl.dot(Q_tile, tl.trans(K_tile)) * scale

        if causal:
            q_offs = q_start + tl.arange(0, Q_TILE_SIZE)
            k_offs = k_tile_id * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            mask = q_offs[:, None] >= k_offs[None, :]
            S_tile = tl.where(mask, S_tile, float("-inf"))

        P_tile = tl.math.exp(S_tile - L_tile[:, None])
        if causal:
            P_tile = tl.where(mask, P_tile, 0.0)

        dV_acc += tl.dot(tl.trans(P_tile).to(dO_tile.dtype), dO_tile)

        dP_tile = tl.dot(dO_tile, tl.trans(V_tile))
        dS_tile = P_tile * (dP_tile - D_tile[:, None]) * scale

        dQ_tile = tl.dot(dS_tile.to(Q_tile.dtype), K_tile)

        q_offs = q_start + tl.arange(0, Q_TILE_SIZE)
        d_offs = tl.arange(0, D_HEAD)
        dQ_ptrs = (
            dQ + batch_id * stride_dqb
            + q_offs[:, None] * stride_dqq
            + d_offs[None, :] * stride_dqd
        )
        mask_dq = q_offs[:, None] < N_CTX

        # 修复 3：数据类型需要一致！
        tl.atomic_add(
            dQ_ptrs,
            dQ_tile.to(dQ.dtype.element_ty),
            mask=mask_dq,
        )

        dK_acc += tl.dot(tl.trans(dS_tile).to(Q_tile.dtype), Q_tile)

        Q_block_ptr = tl.advance(Q_block_ptr, (Q_TILE_SIZE, 0))
        dO_block_ptr = tl.advance(dO_block_ptr, (Q_TILE_SIZE, 0))
        L_block_ptr = tl.advance(L_block_ptr, (Q_TILE_SIZE,))
        D_block_ptr = tl.advance(D_block_ptr, (Q_TILE_SIZE,))
        # dQ_block_ptr = tl.advance(dQ_block_ptr, (Q_TILE_SIZE, 0))

    dK_store_ptr = tl.make_block_ptr(
        base=dK + batch_id * stride_dkb, shape=(N_KEYS, D_HEAD), strides=(stride_dkk, stride_dkd),
        offsets=(k_tile_id * K_TILE_SIZE, 0), block_shape=(K_TILE_SIZE, D_HEAD), order=(1, 0)
    )
    dV_store_ptr = tl.make_block_ptr(
        base=dV + batch_id * stride_dvb, shape=(N_KEYS, D_HEAD), strides=(stride_dvk, stride_dvd),
        offsets=(k_tile_id * K_TILE_SIZE, 0), block_shape=(K_TILE_SIZE, D_HEAD), order=(1, 0)
    )
    tl.store(dK_store_ptr, dK_acc.to(dK.dtype.element_ty), boundary_check=(0,))
    tl.store(dV_store_ptr, dV_acc.to(dV.dtype.element_ty), boundary_check=(0,))


# nn.Module 包装（basic_module.py 里调用）
class FlashAttention2Triton(nn.Module):
    """
    兼容 basic_module.py 的调用方式：
        self.attention = FlashAttention2Triton(causal=True)
        out = self.attention(Q, K, V)

    Q/K/V 的 dtype 由调用方决定：
        - 训练：autocast 下自动是 bf16/fp16
        - 测试：显式传 fp16/bf16
        - 不需要手动管理精度，kernel 内部按 dtype 兼容处理
    """
    def __init__(self, causal: bool = False):
        super().__init__()
        self.causal = causal

    def forward(self, Q, K, V):
        return _FlashAttnFn.apply(Q, K, V, self.causal)


# =====测试=======
def test_flash_attention(causal=False, atol=1e-2, rtol=1e-2, dtype=torch.float16):
    import torch.nn.functional as F
    print(f"\n========== 测试 {'Causal' if causal else 'Non-Causal'} | dtype={dtype} ==========")
    torch.manual_seed(42)
    B, H, L, D = 2, 4, 128, 64

    q_pt = torch.randn(B, H, L, D, device="cuda", dtype=dtype, requires_grad=True)
    k_pt = torch.randn(B, H, L, D, device="cuda", dtype=dtype, requires_grad=True)
    v_pt = torch.randn(B, H, L, D, device="cuda", dtype=dtype, requires_grad=True)
    dO = torch.randn(B, H, L, D, device="cuda", dtype=dtype)

    q_3d = q_pt.detach().clone().view(B * H, L, D).contiguous().requires_grad_(True)
    k_3d = k_pt.detach().clone().view(B * H, L, D).contiguous().requires_grad_(True)
    v_3d = v_pt.detach().clone().view(B * H, L, D).contiguous().requires_grad_(True)

    out_pt = F.scaled_dot_product_attention(q_pt, k_pt, v_pt, is_causal=causal)

    attn = FlashAttention2Triton(causal=causal)
    out_3d = attn(q_3d, k_3d, v_3d)
    out_triton = out_3d.view(B, H, L, D)

    diff_O = torch.abs(out_pt.float() - out_triton.float())
    print(f"前向 O 最大绝对误差: {diff_O.max().item():.6f}")
    assert torch.allclose(out_pt.float(), out_triton.float(), atol=atol, rtol=rtol), "前向不匹配"

    out_pt.backward(dO)
    out_triton.backward(dO)

    for name, ref, mine in [
        ("dQ", q_pt.grad, q_3d.grad.view(B, H, L, D)),
        ("dK", k_pt.grad, k_3d.grad.view(B, H, L, D)),
        ("dV", v_pt.grad, v_3d.grad.view(B, H, L, D)),
    ]:
        diff = torch.abs(ref.float() - mine.float())
        print(f"反向 {name} 最大绝对误差: {diff.max().item():.6f}")
        assert torch.allclose(ref.float(), mine.float(), atol=atol, rtol=rtol), f"{name} 不匹配"

    print(f"✅ dtype={dtype} 测试通过")


if __name__ == "__main__":
    # fp16 测试
    test_flash_attention(causal=True, dtype=torch.float16, atol=1e-2, rtol=1e-2)

    # bf16 测试
    if torch.cuda.is_bf16_supported():
        test_flash_attention(causal=True, dtype=torch.bfloat16, atol=2e-2, rtol=2e-2)
    else:
        print("[skip] 当前 GPU 不支持 bf16")

