# Fused Triton dequantization kernels for bit-packed GGUF K-quant & IQ formats (Q4_K, Q6_K, Q5_K, Q3_K, Q2_K, IQ4_XS).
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
