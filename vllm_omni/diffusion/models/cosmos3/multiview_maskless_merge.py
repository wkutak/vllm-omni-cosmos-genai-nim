# ruff: noqa: N803
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused Triton kernels for the maskless Cosmos3 merge (CUDA only).

``merge_pass_`` folds one varlen pass into the FP32 accumulators in place with
one launch: it scatters through the pass's ``q_index`` (or runs over identity
rows) and evaluates the same arithmetic, in the same order, as the
``torch.compile``-d :func:`multiview_maskless_attention.merge_step` (Inductor
lowers ``sigmoid`` to ``tl.sigmoid`` and ``logsigmoid`` through its
``minimum(0, x) - log1p(exp(-|x|))`` decomposition with libdevice ``exp`` and
``log1p``), so the fused and the chunked merge give bit-identical results.

``gather_mixed_kv`` packs keys and values from the ``[UND | GEN]`` key stream
(index ``< num_und`` reads ``k_und``/``v_und``) in one launch, without a
concatenated copy of the GEN keys.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_PAIRS_PER_PROGRAM = 32


@triton.jit
def _merge_pass_kernel(
    acc_ptr,
    acc_lse_ptr,
    out_ptr,
    lse_ptr,
    index_ptr,
    num_pairs,
    heads,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IDENTITY: tl.constexpr,
    SEED: tl.constexpr,
):
    # One (pass row, head) pair per M lane; HEAD_DIM along D.
    pair = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    pair_mask = pair < num_pairs
    row = pair // heads
    head = pair - row * heads
    if IDENTITY:
        target = row
    else:
        target = tl.load(index_ptr + row, mask=pair_mask, other=0).to(tl.int64)
    acc_pair = target * heads + head
    dim = tl.arange(0, BLOCK_D)
    mask = pair_mask[:, None] & (dim < HEAD_DIM)[None, :]
    out_offsets = pair[:, None] * HEAD_DIM + dim[None, :]
    acc_offsets = acc_pair[:, None] * HEAD_DIM + dim[None, :]

    lse = tl.load(lse_ptr + pair, mask=pair_mask, other=0.0)
    out = tl.load(out_ptr + out_offsets, mask=mask, other=0.0).to(tl.float32)
    if SEED:
        tl.store(acc_ptr + acc_offsets, out, mask=mask)
        tl.store(acc_lse_ptr + acc_pair, lse, mask=pair_mask)
    else:
        acc_lse = tl.load(acc_lse_ptr + acc_pair, mask=pair_mask, other=0.0)
        acc = tl.load(acc_ptr + acc_offsets, mask=mask, other=0.0)
        # merge_step: weight = sigmoid(lse - acc_lse); acc - weight * (acc - out)
        weight = tl.sigmoid(lse - acc_lse)
        acc = acc - weight[:, None] * (acc - out)
        # acc_lse - logsigmoid(acc_lse - lse), logsigmoid(x) = min(0, x) - log1p(exp(-|x|))
        diff = acc_lse - lse
        log_sigmoid = tl.minimum(0.0, diff, tl.PropagateNan.ALL) - libdevice.log1p(libdevice.exp(-tl.abs(diff)))
        tl.store(acc_ptr + acc_offsets, acc, mask=mask)
        tl.store(acc_lse_ptr + acc_pair, acc_lse - log_sigmoid, mask=pair_mask)


def merge_pass_(
    acc: torch.Tensor,
    acc_lse: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    q_index: torch.Tensor | None,
    *,
    seed: bool,
) -> None:
    """Merge (or with ``seed`` write) one pass into ``acc[q_index]``/``acc_lse[q_index]`` in place.

    ``acc`` is FP32 ``[tokens, H, D]``, ``acc_lse`` FP32 ``[tokens, H]``, ``out``
    ``[rows, H, D]`` in any float dtype, ``lse`` FP32 ``[rows, H]``.  ``q_index``
    ``None`` means rows map to themselves.  ``q_index`` must not repeat a row.
    """
    rows, heads, head_dim = out.shape
    if acc.dtype != torch.float32 or acc_lse.dtype != torch.float32 or lse.dtype != torch.float32:
        raise ValueError("Fused maskless merge requires FP32 accumulators and LSE.")
    if not (acc.is_contiguous() and acc_lse.is_contiguous()):
        raise ValueError("Fused maskless merge requires contiguous accumulators.")
    if acc.shape[1:] != (heads, head_dim) or acc_lse.shape != acc.shape[:2] or lse.shape != (rows, heads):
        raise ValueError("Fused maskless merge geometry mismatch.")
    if q_index is None and rows > acc.shape[0]:
        raise ValueError("Fused maskless merge identity pass exceeds the accumulator.")
    out, lse = out.contiguous(), lse.contiguous()
    num_pairs = rows * heads
    if num_pairs == 0:
        return
    grid = (triton.cdiv(num_pairs, _PAIRS_PER_PROGRAM),)
    _merge_pass_kernel[grid](
        acc,
        acc_lse,
        out,
        lse,
        q_index if q_index is not None else lse,
        num_pairs,
        heads,
        HEAD_DIM=head_dim,
        BLOCK_M=_PAIRS_PER_PROGRAM,
        BLOCK_D=triton.next_power_of_2(head_dim),
        IDENTITY=q_index is None,
        SEED=seed,
    )


@triton.jit
def _gather_mixed_kv_kernel(
    k_und_ptr,
    v_und_ptr,
    k_ptr,
    v_ptr,
    index_ptr,
    k_out_ptr,
    v_out_ptr,
    num_und,
    und_row_stride_k,
    und_row_stride_v,
    gen_row_stride_k,
    gen_row_stride_v,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    source = tl.load(index_ptr + row).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < ROW
    if source < num_und:
        keys = tl.load(k_und_ptr + source * und_row_stride_k + cols, mask=mask)
        values = tl.load(v_und_ptr + source * und_row_stride_v + cols, mask=mask)
    else:
        keys = tl.load(k_ptr + (source - num_und) * gen_row_stride_k + cols, mask=mask)
        values = tl.load(v_ptr + (source - num_und) * gen_row_stride_v + cols, mask=mask)
    destination = row.to(tl.int64) * ROW + cols
    tl.store(k_out_ptr + destination, keys, mask=mask)
    tl.store(v_out_ptr + destination, values, mask=mask)


def _rows(tensor: torch.Tensor) -> torch.Tensor:
    """``[n, H, D]`` with each row's ``H*D`` elements contiguous (row stride free)."""
    if tensor.shape[0] and (tensor.stride(2) != 1 or tensor.stride(1) != tensor.shape[2]):
        tensor = tensor.contiguous()
    return tensor


def gather_mixed_kv(
    k_und: torch.Tensor, v_und: torch.Tensor, k: torch.Tensor, v: torch.Tensor, index: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of ``cat([k_und, k])`` and ``cat([v_und, v])`` at ``index``, in one launch."""
    k_und, v_und, k, v = (_rows(tensor) for tensor in (k_und, v_und, k, v))
    row = k.shape[1] * k.shape[2]
    k_out = torch.empty((index.numel(), *k.shape[1:]), dtype=k.dtype, device=k.device)
    v_out = torch.empty_like(k_out)
    if index.numel():
        _gather_mixed_kv_kernel[(index.numel(),)](
            k_und,
            v_und,
            k,
            v,
            index,
            k_out,
            v_out,
            k_und.shape[0],
            k_und.stride(0),
            v_und.stride(0),
            k.stride(0),
            v.stride(0),
            ROW=row,
            BLOCK=triton.next_power_of_2(row),
        )
    return k_out, v_out
