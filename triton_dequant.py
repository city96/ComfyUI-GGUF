# Fused Triton dequantization kernels for bit-packed GGUF formats (Q8_0, Q4_K, Q6_K, Q5_K, Q3_K, Q2_K, IQ4_XS).
# Optional acceleration: falls back cleanly to pure-PyTorch dequant.py when Triton or CUDA is unavailable.
import torch

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except Exception:
    TRITON_AVAILABLE = False

_IQ4_KVALUES_CACHE = {}
_IQ4_KVALUES_CPU = torch.tensor(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=torch.int8,
)


def _iq4_kvalues_on(device):
    t = _IQ4_KVALUES_CACHE.get(device)
    if t is None:
        t = _IQ4_KVALUES_CPU.to(device)
        _IQ4_KVALUES_CACHE[device] = t
    return t


if TRITON_AVAILABLE:
    @triton.jit
    def _dequant_q4_k_kernel(
        src_ptr,
        dst_ptr,
        n_blocks,
        BLOCKS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
        blk_mask = blk_ids < n_blocks
        base = blk_ids[:, None] * 144

        # d (offset 0..1) and dmin (offset 2..3) as fp16
        d0 = tl.load(src_ptr + base + 0, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d1 = tl.load(src_ptr + base + 1, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        dm0 = tl.load(src_ptr + base + 2, mask=blk_mask[:, None], other=0).to(tl.uint16)
        dm1 = tl.load(src_ptr + base + 3, mask=blk_mask[:, None], other=0).to(tl.uint16)
        dmin = (dm0 | (dm1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        # 256 elements per block: sub-block s = elem // 32 (0..7)
        elem = tl.arange(0, 256)[None, :]
        sub = elem >> 5            # 0..7
        is_hi_sub = sub >= 4
        k = sub & 3                # 0..3

        # Unpack 6-bit scale & min per sub-block from 12-byte scales at offset 4..15
        s_lo = tl.load(src_ptr + base + 4 + k, mask=blk_mask[:, None], other=0).to(tl.int32)
        s_mid = tl.load(src_ptr + base + 8 + k, mask=blk_mask[:, None], other=0).to(tl.int32)
        s_hi = tl.load(src_ptr + base + 12 + k, mask=blk_mask[:, None], other=0).to(tl.int32)

        sc = tl.where(is_hi_sub, (s_hi & 0x0F) | ((s_lo >> 2) & 0x30), s_lo & 0x3F).to(tl.float32)
        m = tl.where(is_hi_sub, (s_hi >> 4) | ((s_mid >> 2) & 0x30), s_mid & 0x3F).to(tl.float32)

        # Unpack 4-bit nibbles from 128-byte qs at offset 16..143
        g = sub >> 1               # 0..3
        is_hi_nib = sub & 1        # 0 or 1
        j = elem & 31              # 0..31
        qs_byte = tl.load(src_ptr + base + 16 + g * 32 + j, mask=blk_mask[:, None], other=0).to(tl.int32)
        q = ((qs_byte >> (is_hi_nib * 4)) & 0x0F).to(tl.float32)

        out = (d * sc) * q - (dmin * m)
        out_offs = blk_ids[:, None] * 256 + elem
        tl.store(dst_ptr + out_offs, out, mask=blk_mask[:, None])


    @triton.jit
    def _dequant_q6_k_kernel(
        src_ptr,
        dst_ptr,
        n_blocks,
        BLOCKS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
        blk_mask = blk_ids < n_blocks
        base = blk_ids[:, None] * 210

        # d (offset 208..209) as fp16
        d0 = tl.load(src_ptr + base + 208, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d1 = tl.load(src_ptr + base + 209, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        elem = tl.arange(0, 256)[None, :]
        half = elem >> 7           # 0 or 1
        rem = elem & 127           # 0..127

        # ql: 128 bytes at offset 0..127
        ql_idx = half * 64 + (rem & 63)
        ql_shift = (rem >> 6) * 4
        ql_byte = tl.load(src_ptr + base + ql_idx, mask=blk_mask[:, None], other=0).to(tl.int32)
        ql = (ql_byte >> ql_shift) & 0x0F

        # qh: 64 bytes at offset 128..191
        qh_idx = 128 + half * 32 + (rem & 31)
        qh_shift = (rem >> 5) * 2
        qh_byte = tl.load(src_ptr + base + qh_idx, mask=blk_mask[:, None], other=0).to(tl.int32)
        qh = (qh_byte >> qh_shift) & 0x03

        q = ((ql | (qh << 4)) - 32).to(tl.float32)

        # scales: 16 signed int8 bytes at offset 192..207
        sub = elem >> 4            # 0..15
        sc_u8 = tl.load(src_ptr + base + 192 + sub, mask=blk_mask[:, None], other=0)
        sc = sc_u8.to(tl.int8, bitcast=True).to(tl.float32)

        out = (d * sc) * q
        out_offs = blk_ids[:, None] * 256 + elem
        tl.store(dst_ptr + out_offs, out, mask=blk_mask[:, None])


    @triton.jit
    def _dequant_q5_k_kernel(
        src_ptr,
        dst_ptr,
        n_blocks,
        BLOCKS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
        blk_mask = blk_ids < n_blocks
        base = blk_ids[:, None] * 176

        d0 = tl.load(src_ptr + base + 0, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d1 = tl.load(src_ptr + base + 1, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        dm0 = tl.load(src_ptr + base + 2, mask=blk_mask[:, None], other=0).to(tl.uint16)
        dm1 = tl.load(src_ptr + base + 3, mask=blk_mask[:, None], other=0).to(tl.uint16)
        dmin = (dm0 | (dm1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        elem = tl.arange(0, 256)[None, :]
        sub = elem >> 5
        is_hi_sub = sub >= 4
        k = sub & 3

        s_lo = tl.load(src_ptr + base + 4 + k, mask=blk_mask[:, None], other=0).to(tl.int32)
        s_mid = tl.load(src_ptr + base + 8 + k, mask=blk_mask[:, None], other=0).to(tl.int32)
        s_hi = tl.load(src_ptr + base + 12 + k, mask=blk_mask[:, None], other=0).to(tl.int32)

        sc = tl.where(is_hi_sub, (s_hi & 0x0F) | ((s_lo >> 2) & 0x30), s_lo & 0x3F).to(tl.float32)
        m = tl.where(is_hi_sub, (s_hi >> 4) | ((s_mid >> 2) & 0x30), s_mid & 0x3F).to(tl.float32)

        j = elem & 31
        qh_byte = tl.load(src_ptr + base + 16 + j, mask=blk_mask[:, None], other=0).to(tl.int32)
        qh = (qh_byte >> sub) & 1

        g = sub >> 1
        is_hi_nib = sub & 1
        qs_byte = tl.load(src_ptr + base + 48 + g * 32 + j, mask=blk_mask[:, None], other=0).to(tl.int32)
        ql = (qs_byte >> (is_hi_nib * 4)) & 0x0F

        q = (ql | (qh << 4)).to(tl.float32)
        out = (d * sc) * q - (dmin * m)
        out_offs = blk_ids[:, None] * 256 + elem
        tl.store(dst_ptr + out_offs, out, mask=blk_mask[:, None])


    @triton.jit
    def _dequant_q3_k_kernel(
        src_ptr,
        dst_ptr,
        n_blocks,
        BLOCKS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
        blk_mask = blk_ids < n_blocks
        base = blk_ids[:, None] * 110

        d0 = tl.load(src_ptr + base + 108, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d1 = tl.load(src_ptr + base + 109, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        elem = tl.arange(0, 256)[None, :]
        sub = elem >> 4            # 0..15
        lsc_b = tl.load(src_ptr + base + 96 + (sub & 7), mask=blk_mask[:, None], other=0).to(tl.int32)
        hsc_b = tl.load(src_ptr + base + 104 + (sub & 3), mask=blk_mask[:, None], other=0).to(tl.int32)
        lsc = (lsc_b >> ((sub >> 3) * 4)) & 0x0F
        hsc = (hsc_b >> ((sub >> 2) * 2)) & 0x03
        sc = ((lsc | (hsc << 4)) - 32).to(tl.float32)

        half = elem >> 7
        rem = elem & 127
        qs_b = tl.load(src_ptr + base + 32 + half * 32 + (rem & 31), mask=blk_mask[:, None], other=0).to(tl.int32)
        ql = (qs_b >> ((rem >> 5) * 2)) & 3

        hm_b = tl.load(src_ptr + base + (elem & 31), mask=blk_mask[:, None], other=0).to(tl.int32)
        qh = ((hm_b >> (elem >> 5)) & 1) ^ 1

        q = (ql - (qh << 2)).to(tl.float32)
        out = (d * sc) * q
        out_offs = blk_ids[:, None] * 256 + elem
        tl.store(dst_ptr + out_offs, out, mask=blk_mask[:, None])


    @triton.jit
    def _dequant_q2_k_kernel(
        src_ptr,
        dst_ptr,
        n_blocks,
        BLOCKS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
        blk_mask = blk_ids < n_blocks
        base = blk_ids[:, None] * 84

        d0 = tl.load(src_ptr + base + 80, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d1 = tl.load(src_ptr + base + 81, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        dm0 = tl.load(src_ptr + base + 82, mask=blk_mask[:, None], other=0).to(tl.uint16)
        dm1 = tl.load(src_ptr + base + 83, mask=blk_mask[:, None], other=0).to(tl.uint16)
        dmin = (dm0 | (dm1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        elem = tl.arange(0, 256)[None, :]
        sub = elem >> 4
        sc_b = tl.load(src_ptr + base + sub, mask=blk_mask[:, None], other=0).to(tl.int32)
        sc = (sc_b & 0x0F).to(tl.float32)
        m = (sc_b >> 4).to(tl.float32)

        half = elem >> 7
        rem = elem & 127
        qs_b = tl.load(src_ptr + base + 16 + half * 32 + (rem & 31), mask=blk_mask[:, None], other=0).to(tl.int32)
        q = ((qs_b >> ((rem >> 5) * 2)) & 3).to(tl.float32)

        out = (d * sc) * q - (dmin * m)
        out_offs = blk_ids[:, None] * 256 + elem
        tl.store(dst_ptr + out_offs, out, mask=blk_mask[:, None])


    @triton.jit
    def _dequant_iq4_xs_kernel(
        src_ptr,
        kvalues_ptr,
        dst_ptr,
        n_blocks,
        BLOCKS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
        blk_mask = blk_ids < n_blocks
        base = blk_ids[:, None] * 136

        d0 = tl.load(src_ptr + base + 0, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d1 = tl.load(src_ptr + base + 1, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        sh0 = tl.load(src_ptr + base + 2, mask=blk_mask[:, None], other=0).to(tl.int32)
        sh1 = tl.load(src_ptr + base + 3, mask=blk_mask[:, None], other=0).to(tl.int32)
        scales_h = sh0 | (sh1 << 8)

        elem = tl.arange(0, 256)[None, :]
        sub = elem >> 5            # 0..7
        sl_b = tl.load(src_ptr + base + 4 + (sub >> 1), mask=blk_mask[:, None], other=0).to(tl.int32)
        sl = (sl_b >> ((sub & 1) * 4)) & 0x0F
        sh = (scales_h >> (sub * 2)) & 0x03
        sc = ((sl | (sh << 4)) - 32).to(tl.float32)

        rem = elem & 31
        qs_b = tl.load(src_ptr + base + 8 + sub * 16 + (rem & 15), mask=blk_mask[:, None], other=0).to(tl.int32)
        q_idx = (qs_b >> ((rem >> 4) * 4)) & 0x0F
        kv = tl.load(kvalues_ptr + q_idx).to(tl.float32)

        out = (d * sc) * kv
        out_offs = blk_ids[:, None] * 256 + elem
        tl.store(dst_ptr + out_offs, out, mask=blk_mask[:, None])


def dequantize_q4_k_triton(blocks: torch.Tensor, dtype=None) -> torch.Tensor:
    n_blocks = blocks.shape[0]
    out_dtype = torch.float16 if dtype is None else dtype
    out = torch.empty((n_blocks, 256), device=blocks.device, dtype=out_dtype)
    src = blocks.contiguous().view(-1)
    BLOCKS_PER_PROG = 4
    grid = (triton.cdiv(n_blocks, BLOCKS_PER_PROG),)
    _dequant_q4_k_kernel[grid](src, out, n_blocks, BLOCKS_PER_PROG=BLOCKS_PER_PROG)
    return out


def dequantize_q6_k_triton(blocks: torch.Tensor, dtype=None) -> torch.Tensor:
    n_blocks = blocks.shape[0]
    out_dtype = torch.float16 if dtype is None else dtype
    out = torch.empty((n_blocks, 256), device=blocks.device, dtype=out_dtype)
    src = blocks.contiguous().view(-1)
    BLOCKS_PER_PROG = 4
    grid = (triton.cdiv(n_blocks, BLOCKS_PER_PROG),)
    _dequant_q6_k_kernel[grid](src, out, n_blocks, BLOCKS_PER_PROG=BLOCKS_PER_PROG)
    return out


def dequantize_q5_k_triton(blocks: torch.Tensor, dtype=None) -> torch.Tensor:
    n_blocks = blocks.shape[0]
    out_dtype = torch.float16 if dtype is None else dtype
    out = torch.empty((n_blocks, 256), device=blocks.device, dtype=out_dtype)
    src = blocks.contiguous().view(-1)
    BLOCKS_PER_PROG = 4
    grid = (triton.cdiv(n_blocks, BLOCKS_PER_PROG),)
    _dequant_q5_k_kernel[grid](src, out, n_blocks, BLOCKS_PER_PROG=BLOCKS_PER_PROG)
    return out


def dequantize_q3_k_triton(blocks: torch.Tensor, dtype=None) -> torch.Tensor:
    n_blocks = blocks.shape[0]
    out_dtype = torch.float16 if dtype is None else dtype
    out = torch.empty((n_blocks, 256), device=blocks.device, dtype=out_dtype)
    src = blocks.contiguous().view(-1)
    BLOCKS_PER_PROG = 4
    grid = (triton.cdiv(n_blocks, BLOCKS_PER_PROG),)
    _dequant_q3_k_kernel[grid](src, out, n_blocks, BLOCKS_PER_PROG=BLOCKS_PER_PROG)
    return out


def dequantize_q2_k_triton(blocks: torch.Tensor, dtype=None) -> torch.Tensor:
    n_blocks = blocks.shape[0]
    out_dtype = torch.float16 if dtype is None else dtype
    out = torch.empty((n_blocks, 256), device=blocks.device, dtype=out_dtype)
    src = blocks.contiguous().view(-1)
    BLOCKS_PER_PROG = 4
    grid = (triton.cdiv(n_blocks, BLOCKS_PER_PROG),)
    _dequant_q2_k_kernel[grid](src, out, n_blocks, BLOCKS_PER_PROG=BLOCKS_PER_PROG)
    return out


if TRITON_AVAILABLE:
    @triton.jit
    def _dequant_q8_0_kernel(
        src_ptr,
        dst_ptr,
        n_blocks,
        BLOCKS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
        blk_mask = blk_ids < n_blocks
        base = blk_ids[:, None] * 34

        d0 = tl.load(src_ptr + base + 0, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d1 = tl.load(src_ptr + base + 1, mask=blk_mask[:, None], other=0).to(tl.uint16)
        d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

        elem = tl.arange(0, 32)[None, :]
        q = tl.load(src_ptr + base + 2 + elem, mask=blk_mask[:, None], other=0).to(tl.int8, bitcast=True).to(tl.float32)

        out = d * q
        out_offs = blk_ids[:, None] * 32 + elem
        tl.store(dst_ptr + out_offs, out.to(dst_ptr.dtype.element_ty), mask=blk_mask[:, None])


def dequantize_q8_0_triton(blocks: torch.Tensor, dtype=None) -> torch.Tensor:
    n_blocks = blocks.shape[0]
    out_dtype = torch.float16 if dtype is None else dtype
    out = torch.empty((n_blocks, 32), device=blocks.device, dtype=out_dtype)
    src = blocks.contiguous().view(-1)
    BLOCKS_PER_PROG = 32
    grid = (triton.cdiv(n_blocks, BLOCKS_PER_PROG),)
    _dequant_q8_0_kernel[grid](src, out, n_blocks, BLOCKS_PER_PROG=BLOCKS_PER_PROG)
    return out


def dequantize_iq4_xs_triton(blocks: torch.Tensor, dtype=None) -> torch.Tensor:
    n_blocks = blocks.shape[0]
    out_dtype = torch.float16 if dtype is None else dtype
    out = torch.empty((n_blocks, 256), device=blocks.device, dtype=out_dtype)
    src = blocks.contiguous().view(-1)
    kv = _iq4_kvalues_on(blocks.device)
    BLOCKS_PER_PROG = 4
    grid = (triton.cdiv(n_blocks, BLOCKS_PER_PROG),)
    _dequant_iq4_xs_kernel[grid](src, kv, out, n_blocks, BLOCKS_PER_PROG=BLOCKS_PER_PROG)
    return out


# ==============================================================================
# Fused Triton GEMV kernels (M = 1) for autoregressive text generation
# Streams quantized rows directly from VRAM without materializing dense weights.
# Single-warp per row (num_warps=1) uses warp-shuffle reductions with zero
# shared-memory barriers and loads packed nibbles once per super-block.
# ==============================================================================
if TRITON_AVAILABLE:
    @triton.jit
    def _gemv_q8_0_kernel(
        x_ptr, w_ptr, y_ptr,
        N, K,
        stride_wn,
        ROWS_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * ROWS_PER_PROG + tl.arange(0, ROWS_PER_PROG)
        row_mask = rows < N
        acc = tl.zeros((ROWS_PER_PROG,), dtype=tl.float32)

        num_blk = K // 32
        offs = tl.arange(0, 32)
        for b in range(0, num_blk):
            x_vec = tl.load(x_ptr + b * 32 + offs).to(tl.float32)
            base = rows[:, None] * stride_wn + b * 34
            d0 = tl.load(w_ptr + base + 0, mask=row_mask[:, None], other=0).to(tl.uint16)
            d1 = tl.load(w_ptr + base + 1, mask=row_mask[:, None], other=0).to(tl.uint16)
            d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)
            q_u8 = tl.load(w_ptr + base + 2 + offs[None, :], mask=row_mask[:, None], other=0)
            q = q_u8.to(tl.int8, bitcast=True).to(tl.float32)
            acc += tl.sum((d * q) * x_vec[None, :], axis=1)

        tl.store(y_ptr + rows, acc.to(y_ptr.dtype.element_ty), mask=row_mask)


    @triton.jit
    def _gemv_q4_k_kernel(
        x_ptr, w_ptr, y_ptr,
        N, K,
        stride_wn,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        row_base = row * stride_wn
        acc = 0.0
        num_sb = K // 256

        # 128 qs bytes -> 256 elements (low nibble = sub 2*g, high nibble = sub 2*g+1)
        idx128 = tl.arange(0, 128)
        g = idx128 >> 5            # 0..3
        j = idx128 & 31            # 0..31
        sub_lo = g * 2             # 0, 2, 4, 6
        sub_hi = sub_lo + 1        # 1, 3, 5, 7
        is_hi_g = g >= 2
        k_lo = sub_lo & 3          # 0, 2, 0, 2
        k_hi = sub_hi & 3          # 1, 3, 1, 3
        x_lo_offs = g * 64 + j
        x_hi_offs = x_lo_offs + 32

        for sb in range(0, num_sb):
            base = row_base + sb * 144
            x_base = sb * 256

            d0 = tl.load(w_ptr + base + 0).to(tl.uint16)
            d1 = tl.load(w_ptr + base + 1).to(tl.uint16)
            d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

            dm0 = tl.load(w_ptr + base + 2).to(tl.uint16)
            dm1 = tl.load(w_ptr + base + 3).to(tl.uint16)
            dmin = (dm0 | (dm1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

            # Low-nibble sub-blocks (0, 2, 4, 6)
            sl0 = tl.load(w_ptr + base + 4 + k_lo).to(tl.int32)
            sm0 = tl.load(w_ptr + base + 8 + k_lo).to(tl.int32)
            sh0 = tl.load(w_ptr + base + 12 + k_lo).to(tl.int32)
            sc_lo = tl.where(is_hi_g, (sh0 & 0x0F) | ((sl0 >> 2) & 0x30), sl0 & 0x3F).to(tl.float32)
            m_lo = tl.where(is_hi_g, (sh0 >> 4) | ((sm0 >> 2) & 0x30), sm0 & 0x3F).to(tl.float32)

            # High-nibble sub-blocks (1, 3, 5, 7)
            sl1 = tl.load(w_ptr + base + 4 + k_hi).to(tl.int32)
            sm1 = tl.load(w_ptr + base + 8 + k_hi).to(tl.int32)
            sh1 = tl.load(w_ptr + base + 12 + k_hi).to(tl.int32)
            sc_hi = tl.where(is_hi_g, (sh1 & 0x0F) | ((sl1 >> 2) & 0x30), sl1 & 0x3F).to(tl.float32)
            m_hi = tl.where(is_hi_g, (sh1 >> 4) | ((sm1 >> 2) & 0x30), sm1 & 0x3F).to(tl.float32)

            # Load 128 qs bytes ONCE
            qs_b = tl.load(w_ptr + base + 16 + idx128).to(tl.int32)
            q_lo = (qs_b & 0x0F).to(tl.float32)
            q_hi = (qs_b >> 4).to(tl.float32)

            x_lo = tl.load(x_ptr + x_base + x_lo_offs).to(tl.float32)
            x_hi = tl.load(x_ptr + x_base + x_hi_offs).to(tl.float32)

            w_lo = (d * sc_lo) * q_lo - (dmin * m_lo)
            w_hi = (d * sc_hi) * q_hi - (dmin * m_hi)
            acc += tl.sum(w_lo * x_lo + w_hi * x_hi, axis=0)

        tl.store(y_ptr + row, acc.to(y_ptr.dtype.element_ty))


    @triton.jit
    def _gemv_q6_k_kernel(
        x_ptr, w_ptr, y_ptr,
        N, K,
        stride_wn,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        row_base = row * stride_wn
        acc = 0.0
        num_sb = K // 256

        elem = tl.arange(0, 256)
        half = elem >> 7
        rem = elem & 127
        ql_idx = half * 64 + (rem & 63)
        ql_shift = (rem >> 6) * 4
        qh_idx = 128 + half * 32 + (rem & 31)
        qh_shift = (rem >> 5) * 2
        sub = elem >> 4

        for sb in range(0, num_sb):
            x_vec = tl.load(x_ptr + sb * 256 + elem).to(tl.float32)
            base = row_base + sb * 210

            d0 = tl.load(w_ptr + base + 208).to(tl.uint16)
            d1 = tl.load(w_ptr + base + 209).to(tl.uint16)
            d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

            ql_b = tl.load(w_ptr + base + ql_idx).to(tl.int32)
            ql = (ql_b >> ql_shift) & 0x0F
            qh_b = tl.load(w_ptr + base + qh_idx).to(tl.int32)
            qh = (qh_b >> qh_shift) & 0x03
            q = ((ql | (qh << 4)) - 32).to(tl.float32)

            sc_u8 = tl.load(w_ptr + base + 192 + sub)
            sc = sc_u8.to(tl.int8, bitcast=True).to(tl.float32)

            acc += tl.sum(((d * sc) * q) * x_vec, axis=0)

        tl.store(y_ptr + row, acc.to(y_ptr.dtype.element_ty))


    @triton.jit
    def _gemv_q5_k_kernel(
        x_ptr, w_ptr, y_ptr,
        N, K,
        stride_wn,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        row_base = row * stride_wn
        acc = 0.0
        num_sb = K // 256

        idx128 = tl.arange(0, 128)
        g = idx128 >> 5
        j = idx128 & 31
        sub_lo = g * 2
        sub_hi = sub_lo + 1
        is_hi_g = g >= 2
        k_lo = sub_lo & 3
        k_hi = sub_hi & 3
        x_lo_offs = g * 64 + j
        x_hi_offs = x_lo_offs + 32

        for sb in range(0, num_sb):
            base = row_base + sb * 176
            x_base = sb * 256

            d0 = tl.load(w_ptr + base + 0).to(tl.uint16)
            d1 = tl.load(w_ptr + base + 1).to(tl.uint16)
            d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

            dm0 = tl.load(w_ptr + base + 2).to(tl.uint16)
            dm1 = tl.load(w_ptr + base + 3).to(tl.uint16)
            dmin = (dm0 | (dm1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

            sl0 = tl.load(w_ptr + base + 4 + k_lo).to(tl.int32)
            sm0 = tl.load(w_ptr + base + 8 + k_lo).to(tl.int32)
            sh0 = tl.load(w_ptr + base + 12 + k_lo).to(tl.int32)
            sc_lo = tl.where(is_hi_g, (sh0 & 0x0F) | ((sl0 >> 2) & 0x30), sl0 & 0x3F).to(tl.float32)
            m_lo = tl.where(is_hi_g, (sh0 >> 4) | ((sm0 >> 2) & 0x30), sm0 & 0x3F).to(tl.float32)

            sl1 = tl.load(w_ptr + base + 4 + k_hi).to(tl.int32)
            sm1 = tl.load(w_ptr + base + 8 + k_hi).to(tl.int32)
            sh1 = tl.load(w_ptr + base + 12 + k_hi).to(tl.int32)
            sc_hi = tl.where(is_hi_g, (sh1 & 0x0F) | ((sl1 >> 2) & 0x30), sl1 & 0x3F).to(tl.float32)
            m_hi = tl.where(is_hi_g, (sh1 >> 4) | ((sm1 >> 2) & 0x30), sm1 & 0x3F).to(tl.float32)

            qh_b = tl.load(w_ptr + base + 16 + j).to(tl.int32)
            qh_lo = (qh_b >> sub_lo) & 1
            qh_hi = (qh_b >> sub_hi) & 1

            qs_b = tl.load(w_ptr + base + 48 + idx128).to(tl.int32)
            q_lo = ((qs_b & 0x0F) | (qh_lo << 4)).to(tl.float32)
            q_hi = ((qs_b >> 4) | (qh_hi << 4)).to(tl.float32)

            x_lo = tl.load(x_ptr + x_base + x_lo_offs).to(tl.float32)
            x_hi = tl.load(x_ptr + x_base + x_hi_offs).to(tl.float32)

            w_lo = (d * sc_lo) * q_lo - (dmin * m_lo)
            w_hi = (d * sc_hi) * q_hi - (dmin * m_hi)
            acc += tl.sum(w_lo * x_lo + w_hi * x_hi, axis=0)

        tl.store(y_ptr + row, acc.to(y_ptr.dtype.element_ty))


    @triton.jit
    def _gemv_iq4_xs_kernel(
        x_ptr, w_ptr, kvalues_ptr, y_ptr,
        N, K,
        stride_wn,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        row_base = row * stride_wn
        acc = 0.0
        num_sb = K // 256

        idx128 = tl.arange(0, 128)
        sub = idx128 >> 4          # 0..7
        j = idx128 & 15            # 0..15
        x_lo_offs = sub * 32 + j
        x_hi_offs = x_lo_offs + 16

        for sb in range(0, num_sb):
            base = row_base + sb * 136
            x_base = sb * 256

            d0 = tl.load(w_ptr + base + 0).to(tl.uint16)
            d1 = tl.load(w_ptr + base + 1).to(tl.uint16)
            d = (d0 | (d1 << 8)).to(tl.float16, bitcast=True).to(tl.float32)

            sh0 = tl.load(w_ptr + base + 2).to(tl.int32)
            sh1 = tl.load(w_ptr + base + 3).to(tl.int32)
            scales_h = sh0 | (sh1 << 8)

            sl_b = tl.load(w_ptr + base + 4 + (sub >> 1)).to(tl.int32)
            sl = (sl_b >> ((sub & 1) * 4)) & 0x0F
            sh = (scales_h >> (sub * 2)) & 0x03
            dl = d * ((sl | (sh << 4)) - 32).to(tl.float32)

            qs_b = tl.load(w_ptr + base + 8 + idx128).to(tl.int32)
            kv_lo = tl.load(kvalues_ptr + (qs_b & 0x0F)).to(tl.float32)
            kv_hi = tl.load(kvalues_ptr + (qs_b >> 4)).to(tl.float32)

            x_lo = tl.load(x_ptr + x_base + x_lo_offs).to(tl.float32)
            x_hi = tl.load(x_ptr + x_base + x_hi_offs).to(tl.float32)
            acc += tl.sum((dl * kv_lo) * x_lo + (dl * kv_hi) * x_hi, axis=0)

        tl.store(y_ptr + row, acc.to(y_ptr.dtype.element_ty))


def fused_ggml_gemv_triton(x: torch.Tensor, qdata: torch.Tensor, qtype, orig_shape, bias=None):
    """Fused Triton GEMV for M=1 decoding (no dense weight dequantization to VRAM).
    Returns None if not M=1 or qtype is unsupported, letting the caller fall back."""
    if not TRITON_AVAILABLE or not x.is_cuda or not qdata.is_cuda:
        return None
    if len(orig_shape) != 2:
        return None
    N, K = int(orig_shape[0]), int(orig_shape[1])
    if x.numel() != K:
        return None

    import gguf
    if qtype == gguf.GGMLQuantizationType.Q8_0:
        if (K % 32) != 0:
            return None
        x_flat = x.reshape(K).contiguous()
        w_flat = qdata.contiguous().view(torch.uint8).view(-1)
        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        ROWS_PER_PROG = 8
        grid = (triton.cdiv(N, ROWS_PER_PROG),)
        _gemv_q8_0_kernel[grid](x_flat, w_flat, out, N, K, (K // 32) * 34, ROWS_PER_PROG=ROWS_PER_PROG)
    elif (K % 256) == 0 and qtype in (
        gguf.GGMLQuantizationType.Q4_K,
        gguf.GGMLQuantizationType.Q6_K,
        gguf.GGMLQuantizationType.Q5_K,
        gguf.GGMLQuantizationType.IQ4_XS,
    ):
        x_flat = x.reshape(K).contiguous()
        w_flat = qdata.contiguous().view(torch.uint8).view(-1)
        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        if qtype == gguf.GGMLQuantizationType.Q4_K:
            _gemv_q4_k_kernel[(N,)](x_flat, w_flat, out, N, K, (K // 256) * 144, num_warps=1)
        elif qtype == gguf.GGMLQuantizationType.Q6_K:
            _gemv_q6_k_kernel[(N,)](x_flat, w_flat, out, N, K, (K // 256) * 210, num_warps=1)
        elif qtype == gguf.GGMLQuantizationType.Q5_K:
            _gemv_q5_k_kernel[(N,)](x_flat, w_flat, out, N, K, (K // 256) * 176, num_warps=1)
        else:
            kv = _iq4_kvalues_on(x.device)
            _gemv_iq4_xs_kernel[(N,)](x_flat, w_flat, kv, out, N, K, (K // 256) * 136, num_warps=1)
    else:
        return None

    if bias is not None:
        out.add_(bias.to(dtype=out.dtype))
    return out.reshape(*x.shape[:-1], N)
