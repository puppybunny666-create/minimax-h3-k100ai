# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

import logging
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as ft_c
from torch.distributed.tensor.experimental._attention import _cp_options

from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_sp_group,
    get_ulysses_parallel_rank,
    get_ulysses_parallel_world_size,
)
from sglang.srt.utils.common import torch_release

_cp_options.enable_load_balance = False

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
        AttentionImpl,
    )

logger = logging.getLogger(__name__)

# Optional exact-layout transpose for USP inputs [1, S, H, D] -> [H, 1, S, D].
# The stock PyTorch permute/contiguous is unusually slow for H=56 on this DTK
# build. This kernel only moves BF16 values; it does not change their bits.
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _usp_shd_to_hsd_kernel(
        x_ptr, out_ptr, S, H, D, stride_s, stride_h, stride_d,
        BS: tl.constexpr, BH: tl.constexpr, BD: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_d = tl.program_id(2)
        s = pid_s * BS + tl.arange(0, BS)
        h = pid_h * BH + tl.arange(0, BH)
        d = pid_d * BD + tl.arange(0, BD)
        mask = (
            (s[:, None, None] < S)
            & (h[None, :, None] < H)
            & (d[None, None, :] < D)
        )
        offsets = (
            s[:, None, None] * stride_s
            + h[None, :, None] * stride_h
            + d[None, None, :] * stride_d
        )
        values = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        out_offsets = (
            h[None, :, None] * S * D
            + s[:, None, None] * D
            + d[None, None, :]
        )
        tl.store(out_ptr + out_offsets, values, mask=mask)
except ImportError:
    triton = None


def _usp_input_layout(x):
    import os

    if (
        os.environ.get("SGLANG_MM_USP_TRITON") == "1"
        and triton is not None
        and x.ndim == 4
        and x.shape[0] == 1
    ):
        _, s_len, heads, head_size = x.shape
        out = torch.empty(
            (heads, 1, s_len, head_size), dtype=x.dtype, device=x.device
        )
        grid = (
            triton.cdiv(s_len, 8),
            triton.cdiv(heads, 8),
            triton.cdiv(head_size, 64),
        )
        _usp_shd_to_hsd_kernel[grid](
            x, out, s_len, heads, head_size,
            x.stride(1), x.stride(2), x.stride(3),
            BS=8, BH=8, BD=64, num_warps=4, num_stages=1,
        )
        return out
    return x.permute(2, 0, 1, 3).contiguous()


def _maybe_wait(tensor: torch.Tensor) -> torch.Tensor:
    """
    When tracing the code, the result tensor is not an AsyncCollectiveTensor,
    so we cannot call ``wait()``.
    """
    if isinstance(tensor, ft_c.AsyncCollectiveTensor):
        return tensor.wait()
    return tensor


def _usp_all_to_all_single(x: torch.Tensor) -> torch.Tensor:
    ulysses_pg = get_sp_group().ulysses_group
    assert ulysses_pg is not None, "Ulysses process group is not initialized."
    x_shape = x.shape
    x = x.flatten().contiguous()
    output = torch.empty_like(x)
    # USP calls this collective many times per denoising step and waits
    # immediately, so avoid the extra wrapper overhead of functional collectives.
    torch.distributed.all_to_all_single(output, x, group=ulysses_pg)
    return output.reshape(x_shape)



# PATCH(usp-scratch): persistent exchange scratch ---------------------------------
# One flat uint8 tensor, referenced forever (survives torch.cuda.empty_cache),
# sliced into per-exchange views so the USP all_gather path never calls
# hipMalloc while distributed compute is in flight (DCU driver deadlock).
_EXCHANGE_SCRATCH = None
_EXCHANGE_SLOTS = 2
_EXCHANGE_CURSOR = 0


def prealloc_exchange_scratch(num_bytes: int, device: str = "cuda") -> None:
    """Allocate (or grow) the persistent scratch. Call at model-load time."""
    global _EXCHANGE_SCRATCH
    need = num_bytes * _EXCHANGE_SLOTS
    if _EXCHANGE_SCRATCH is None or _EXCHANGE_SCRATCH.numel() < need:
        _EXCHANGE_SCRATCH = torch.empty(need, dtype=torch.uint8, device=device)
    globals()["_EXCHANGE_SCRATCH"] = _EXCHANGE_SCRATCH


def _acquire_exchange_slot(x, world: int):
    """Return (scratch, byte_base) for one exchange slot covering world+1 buffers."""
    global _EXCHANGE_CURSOR
    import torch as _torch

    slot_bytes = (world + 1) * x.numel() * x.element_size()
    need = slot_bytes * _EXCHANGE_SLOTS
    if _EXCHANGE_SCRATCH is None or _EXCHANGE_SCRATCH.device != x.device or _EXCHANGE_SCRATCH.numel() < need:
        import inspect as _inspect

        _frame = _inspect.currentframe()
        logger.warning(
            "usp exchange scratch too small/growing at runtime (%d < %d bytes) - "
            "hipMalloc may block; call prealloc_exchange_scratch at load time",
            0 if _EXCHANGE_SCRATCH is None else _EXCHANGE_SCRATCH.numel(),
            need,
        )
        prealloc_exchange_scratch(slot_bytes, device=str(x.device))
    slot = _EXCHANGE_CURSOR
    _EXCHANGE_CURSOR = (_EXCHANGE_CURSOR + 1) % _EXCHANGE_SLOTS
    base = slot * slot_bytes
    return _EXCHANGE_SCRATCH, base
# --------------------------------------------------------------------------------



# PATCH(usp-stream): dedicated stream for exchange collectives (FSDP-style).
# Same-size collectives complete at load time but deadlock at runtime when
# issued on the compute stream amid in-flight kernels; a dedicated
# event-synced stream mirrors the pattern FSDP uses successfully.
_EXCH_STREAM = None


def get_exchange_stream():
    global _EXCH_STREAM
    if _EXCH_STREAM is None:
        _EXCH_STREAM = torch.cuda.Stream()
    return _EXCH_STREAM


def _usp_all_to_all_single_varlen(
    x: torch.Tensor,
    output_split_sizes: list[int],
    input_split_sizes: list[int],
) -> torch.Tensor:
    ulysses_pg = get_sp_group().ulysses_group
    assert ulysses_pg is not None, "Ulysses process group is not initialized."
    # PATCH(usp-world): when the ulysses group spans the entire world, run the
    # exchange on the WORLD group instead - the late-created ulysses NCCL
    # communicator deadlocks at runtime on this RCCL/DTK build while WORLD's
    # communicator (first created) behaves.
    try:
        _w_ranks = sorted(torch.distributed.get_process_group_ranks(ulysses_pg))
        _world_ranks = list(range(torch.distributed.get_world_size()))
        if _w_ranks == _world_ranks:
            ulysses_pg = torch.distributed.group.WORLD
    except Exception:
        pass
    x = x.flatten().contiguous()
    # MiniMax H3 uses uniform sequence shards. For that case the varlen
    # all-to-all is exactly the native equal-split collective; keep the legacy
    # broadcast implementation available for non-uniform inputs and rollback.
    import os as _os_a2a
    if (
        _os_a2a.environ.get("SGLANG_MM_USP_A2A_DIRECT") == "1"
        and len(set(input_split_sizes)) == 1
        and len(set(output_split_sizes)) == 1
        and sum(input_split_sizes) == sum(output_split_sizes) == x.numel()
    ):
        output = torch.empty_like(x)
        dist.all_to_all_single(output, x, group=ulysses_pg)
        return output
    # PATCH(usp-allgather): all_to_all_single with split sizes deadlocks on the
    # K100/RCCL 2.22 stack, and isend/irecv pairs serialize circularly on one
    # process group. Emulate with all_gather + local slicing instead - all
    # ranks' payloads have identical size here because MiniMax H3 enforces
    # seq_len % world == 0, so split lists are uniform.
    world = dist.get_world_size(ulysses_pg)
    rank = dist.get_rank(ulysses_pg)
    # SGLANG_USP_PERF_V1
    import os as _os_usp

    if _os_usp.environ.get("SGLANG_MM_USP_TIME") == "1" or _os_usp.environ.get(
        "SGLANG_MM_USP_TRACE"
    ) == "1":
        import time as _time_usp

    # PERF-C: 累计耗时统计(env 门控, 每 100 次交换打印均值)
    if _os_usp.environ.get("SGLANG_MM_USP_TIME") == "1":
        _st = getattr(_usp_all_to_all_single_varlen, "_st", None)
        if _st is None:
            _st = {"n": 0, "total": 0.0}
            _usp_all_to_all_single_varlen._st = _st
        _t0 = _time_usp.perf_counter()
    # PERF-A: 磁盘探针改为 env 门控(默认关)
    if _os_usp.environ.get("SGLANG_MM_USP_TRACE") == "1":
        _ctr = getattr(_usp_all_to_all_single_varlen, "_ctr", 0) + 1
        _usp_all_to_all_single_varlen._ctr = _ctr
        with open(f"/tmp/usp_rank{rank}.log", "a") as _f:
            _f.write(
                f"{_time_usp.perf_counter():.3f} ENTER {_ctr} x={x.numel()} "
                f"in={input_split_sizes} out={output_split_sizes}\n"
            )
    assert x.numel() == sum(input_split_sizes), (
        f"payload {x.numel()} != sum(input_split_sizes) {sum(input_split_sizes)}"
    )
    offs = [0]
    for n in input_split_sizes:
        offs.append(offs[-1] + n)
    # PATCH(usp-scratch): runtime hipMalloc deadlocks on this DCU stack while
    # async collectives are in flight; use views into the persistent scratch
    # allocated at load time (prealloc_exchange_scratch).
    scratch, base = _acquire_exchange_slot(x, world)
    _per = x.numel() * x.element_size()
    # PATCH(usp-flat): the list-based dist.all_gather deadlocks on this RCCL
    # build for large payloads; use the flat all_gather_into_tensor variant
    # (the same op family FSDP uses successfully) and slice peer views from it.
    flat = scratch[base : base + world * _per].view(x.dtype).reshape(-1)
    gathered = [
        flat[i * x.numel() : (i + 1) * x.numel()].reshape(x.shape)
        for i in range(world)
    ]
    # PERF-B: 原生 all_gather 旁路(env 门控, 含自拷贝语义)
    if _os_usp.environ.get("SGLANG_MM_USP_AG_DIRECT") == "1":
        torch.distributed.all_gather_into_tensor(flat, x, group=ulysses_pg)
    else:
        # PATCH(usp-broadcast-ring): all_gather_into_tensor deadlocks at runtime
        # on this RCCL/DTK build in every variant tried (list/flat/dedicated
        # stream/size-warmed/P2P-disabled), while plain broadcast moves large
        # payloads at runtime in this same pipeline. Emulate all_gather with
        # world broadcasts - each peer broadcasts its chunk into our flat buffer.
        # SGLANG_USP_COPY_FIX_V1: 广播环缺自拷贝 — x 必须先进本 rank 槽位再广播
        flat[rank * x.numel() : (rank + 1) * x.numel()].copy_(x)
        _cur = torch.cuda.current_stream()
        _es = get_exchange_stream()
        _es.wait_stream(_cur)
        with torch.cuda.stream(_es):
            _n = x.numel()
            _ranks = torch.distributed.get_process_group_ranks(ulysses_pg)
            for _peer in range(world):
                _chunk = flat[_peer * _n : (_peer + 1) * _n]
                torch.distributed.broadcast(_chunk, src=_ranks[_peer], group=ulysses_pg)
        _cur.wait_stream(_es)
    if _os_usp.environ.get("SGLANG_MM_USP_TIME") == "1":
        _st["n"] += 1
        _st["total"] += _time_usp.perf_counter() - _t0
        if _st["n"] % 100 == 0 and rank == 0:
            print(
                f"[usp-time] n={_st['n']} avg_ms={_st['total'] / _st['n'] * 1000:.2f} "
                f"payload={x.numel()}",
                flush=True,
            )
    out = (
        scratch[base + world * _per : base + (world + 1) * _per]
        .view(x.dtype)
        .reshape(-1)
    )
    out_off = 0
    for peer in range(world):
        chunk = gathered[peer][offs[rank] : offs[rank + 1]]
        n = chunk.numel()
        assert n == output_split_sizes[peer], (
            f"non-uniform split lists unsupported by usp-allgather emulation: "
            f"peer={peer} got={n} expected={output_split_sizes[peer]}"
        )
        out[out_off : out_off + n].copy_(chunk)
        out_off += n
    return out


def _usp_input_all_to_all(x: torch.Tensor, head_dim: int = 1) -> torch.Tensor:
    """
    Perform Ulysses-style input all-to-all over the head dimension.

    Default layout expects heads at dim=1 and sequence at dim=2:
        [b, h, s_local, d] -> [b, h_local, s_global, d]

    If heads are at dim=2 (input is [b, s_local, h, d]), set head_dim=2, and the
    function returns [b, s_global, h_local, d], preserving the original
    head/sequence dim ordering.

    Args:
        x: A 4D tensor with layout [b, *, *, d] where '*' are sequence and heads
        head_dim: Which dimension index corresponds to heads (1 or 2)

    Returns:
        Tensor with the same dim order as input, with heads sharded and sequence gathered.
    """
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return x

    assert x.ndim == 4, f"x must have 4 dimensions, got {x.ndim}"
    assert head_dim in (1, 2), f"head_dim must be 1 or 2, got {head_dim}"

    # Move the dimension to be split (h_global) to dim 0 for all_to_all_single
    if head_dim == 1:
        b, h_global, s_local, d = x.shape
        # Shape transition: [b, h_global, s_local, d] -> [h_global, b, s_local, d]
        permute_order = (1, 0, 2, 3)
    else:  # head_dim == 2
        b, s_local, h_global, d = x.shape
        # Shape transition: [b, s_local, h_global, d] -> [h_global, b, s_local, d]
        permute_order = (2, 0, 1, 3)

    assert (
        h_global % world_size == 0
    ), f"h_global ({h_global}) must be divisible by world_size ({world_size})"

    h_local, s_global = h_global // world_size, s_local * world_size

    x = x.permute(permute_order).contiguous()
    x = _usp_all_to_all_single(x)
    x = x.reshape(world_size, h_local, b, s_local, d)

    # Reorder dims to place 'world_size' adjacent to 's_local' to merge them into 's_global'
    if head_dim == 1:
        # Shape transition: [world_size, h_local, b, s_local, d] -> [b, h_local, world_size, s_local, d]
        x = x.permute(2, 1, 0, 3, 4).contiguous().reshape(b, h_local, s_global, d)
    else:  # head_dim == 2
        # Shape transition: [world_size, h_local, b, s_local, d] -> [b, world_size, s_local, h_local, d]
        x = x.permute(2, 0, 3, 1, 4).contiguous().reshape(b, s_global, h_local, d)

    return x


def _usp_input_all_to_all_varlen(
    x: torch.Tensor, seq_lens: list[int], head_dim: int = 1
) -> torch.Tensor:
    """
    Perform Ulysses-style input all-to-all over the head dimension with variable
    local sequence lengths.

    Default layout expects heads at dim=1 and sequence at dim=2:
        [b, h, s_local, d] -> [b, h_local, s_global, d]

    If heads are at dim=2 (input is [b, s_local, h, d]), set head_dim=2, and the
    function returns [b, s_global, h_local, d], preserving the original
    head/sequence dim ordering.

    Args:
        x: A 4D tensor with layout [b, *, *, d] where '*' are sequence and heads
        seq_lens: Local sequence lengths for each rank in the Ulysses group
        head_dim: Which dimension index corresponds to heads (1 or 2)

    Returns:
        Tensor with the same dim order as input, with heads sharded and sequence gathered.
    """
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return x

    assert x.ndim == 4, f"x must have 4 dimensions, got {x.ndim}"
    assert head_dim in (1, 2), f"head_dim must be 1 or 2, got {head_dim}"
    assert (
        len(seq_lens) == world_size
    ), f"seq_lens must have length {world_size}, got {len(seq_lens)}"

    import os as _os_ag_hook
    if _os_ag_hook.environ.get("SGLANG_MM_USP_ALLGATHER") == "1":
        # SGLANG_USP_ALLGATHER_V1 in
        return _usp_allgather_input(x, seq_lens, head_dim)
    rank = get_ulysses_parallel_rank()

    # Move the dimension to be split (h_global) to dim 0 for all_to_all_single
    if head_dim == 1:
        b, h_global, s_local, d = x.shape
        # Shape transition: [b, h_global, s_local, d] -> [h_global, b, s_local, d]
        permute_order = (1, 0, 2, 3)
    else:  # head_dim == 2
        b, s_local, h_global, d = x.shape
        # Shape transition: [b, s_local, h_global, d] -> [h_global, b, s_local, d]
        permute_order = (2, 0, 1, 3)

    assert (
        s_local == seq_lens[rank]
    ), f"s_local ({s_local}) must equal seq_lens[{rank}] ({seq_lens[rank]})"
    assert (
        h_global % world_size == 0
    ), f"h_global ({h_global}) must be divisible by world_size ({world_size})"

    h_local = h_global // world_size

    if head_dim == 2:
        x = _usp_input_layout(x)
    else:
        x = x.permute(permute_order).contiguous()
    x = x.reshape(world_size, h_local, b, s_local, d)
    input_split_sizes = [h_local * b * s_local * d] * world_size
    output_split_sizes = [h_local * b * seq_len * d for seq_len in seq_lens]
    x = _usp_all_to_all_single_varlen(x, output_split_sizes, input_split_sizes)

    chunks = []
    offset = 0
    for seq_len, split_size in zip(seq_lens, output_split_sizes):
        chunk = x[offset : offset + split_size].reshape(h_local, b, seq_len, d)
        chunks.append(chunk)
        offset += split_size
    x = torch.cat(chunks, dim=2)

    if head_dim == 1:
        # Shape transition: [h_local, b, s_global, d] -> [b, h_local, s_global, d]
        x = x.permute(1, 0, 2, 3).contiguous()
    else:  # head_dim == 2
        # Shape transition: [h_local, b, s_global, d] -> [b, s_global, h_local, d]
        x = x.permute(1, 2, 0, 3).contiguous()

    return x


def _usp_output_all_to_all(x: torch.Tensor, head_dim: int = 1) -> torch.Tensor:
    """
    Perform Ulysses-style output all-to-all over the head dimension (inverse of input).

    Default layout expects heads at dim=1 and sequence at dim=2:
        [b, h_local, s, d] -> [b, h, s_local, d]

    If heads are at dim=2 (input is [b, s_global, h // world_size, d]), set head_dim=2,
    and the function returns [b, s_local, h, d], preserving the original head/sequence
    dim ordering.

    Args:
        x: A 4D tensor with layout [b, *, *, d] where '*' are sequence and heads
        head_dim: Which dimension index corresponds to heads (1 or 2)

    Returns:
        Tensor with the same dim order as input, with heads gathered and sequence sharded.
    """
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return x

    assert x.ndim == 4, f"x must have 4 dimensions, got {x.ndim}"
    assert head_dim in (1, 2), f"head_dim must be 1 or 2, got {head_dim}"

    # Move the dimension to be split (s_global) to dim 0 for all_to_all_single
    if head_dim == 1:
        b, h_local, s_global, d = x.shape
        # Shape transition: [b, h_local, s_global, d] -> [s_global, b, h_local, d]
        permute_order = (2, 0, 1, 3)
    else:  # head_dim == 2
        b, s_global, h_local, d = x.shape
        # Shape transition: [b, s_global, h_local, d] -> [s_global, b, h_local, d]
        permute_order = (1, 0, 2, 3)

    assert (
        s_global % world_size == 0
    ), f"s_global ({s_global}) must be divisible by world_size ({world_size})"

    s_local, h_global = s_global // world_size, h_local * world_size

    x = x.permute(permute_order).contiguous()
    x = _usp_all_to_all_single(x)
    x = x.reshape(world_size, s_local, b, h_local, d)

    # Reorder dims to place 'world_size' adjacent to 'h_local' to merge them into 'h_global'
    if head_dim == 1:
        # Shape transition: [world_size, s_local, b, h_local, d] -> [b, world_size, h_local, s_local, d]
        x = x.permute(2, 0, 3, 1, 4).contiguous().reshape(b, h_global, s_local, d)
    else:  # head_dim == 2
        # Shape transition: [world_size, s_local, b, h_local, d] -> [b, s_local, world_size, h_local, d]
        x = x.permute(2, 1, 0, 3, 4).contiguous().reshape(b, s_local, h_global, d)

    return x


def _usp_output_all_to_all_varlen(
    x: torch.Tensor, seq_lens: list[int], head_dim: int = 1
) -> torch.Tensor:
    """
    Perform Ulysses-style output all-to-all over the head dimension (inverse of input)
    with variable local sequence lengths.

    Default layout expects heads at dim=1 and sequence at dim=2:
        [b, h_local, s, d] -> [b, h, s_local, d]

    If heads are at dim=2 (input is [b, s_global, h // world_size, d]), set head_dim=2,
    and the function returns [b, s_local, h, d], preserving the original head/sequence
    dim ordering.

    Args:
        x: A 4D tensor with layout [b, *, *, d] where '*' are sequence and heads
        seq_lens: Local sequence lengths for each rank in the Ulysses group
        head_dim: Which dimension index corresponds to heads (1 or 2)

    Returns:
        Tensor with the same dim order as input, with heads gathered and sequence sharded.
    """
    world_size = get_ulysses_parallel_world_size()
    if world_size <= 1:
        return x

    assert x.ndim == 4, f"x must have 4 dimensions, got {x.ndim}"
    assert head_dim in (1, 2), f"head_dim must be 1 or 2, got {head_dim}"
    assert (
        len(seq_lens) == world_size
    ), f"seq_lens must have length {world_size}, got {len(seq_lens)}"

    import os as _os_ag_hook
    if _os_ag_hook.environ.get("SGLANG_MM_USP_ALLGATHER") == "1":
        # SGLANG_USP_ALLGATHER_V1 out
        return _usp_allgather_output(x, seq_lens, head_dim)
    rank = get_ulysses_parallel_rank()

    # Move the sequence dimension to dim 2 for splitting across seq_lens
    if head_dim == 1:
        b, h_local, s_global, d = x.shape
        # Shape transition: [b, h_local, s_global, d] -> [h_local, b, s_global, d]
        permute_order = (1, 0, 2, 3)
    else:  # head_dim == 2
        b, s_global, h_local, d = x.shape
        # Shape transition: [b, s_global, h_local, d] -> [h_local, b, s_global, d]
        permute_order = (2, 0, 1, 3)

    assert s_global == sum(
        seq_lens
    ), f"s_global ({s_global}) must equal sum(seq_lens) ({sum(seq_lens)})"

    s_local = seq_lens[rank]

    x = x.permute(permute_order).contiguous()
    input_chunks = []
    start = 0
    for seq_len in seq_lens:
        end = start + seq_len
        input_chunks.append(x[:, :, start:end, :].contiguous().reshape(-1))
        start = end
    x = torch.cat(input_chunks, dim=0)
    input_split_sizes = [h_local * b * seq_len * d for seq_len in seq_lens]
    output_split_sizes = [h_local * b * s_local * d] * world_size
    x = _usp_all_to_all_single_varlen(x, output_split_sizes, input_split_sizes)

    chunks = []
    offset = 0
    for split_size in output_split_sizes:
        chunk = x[offset : offset + split_size].reshape(h_local, b, s_local, d)
        chunks.append(chunk)
        offset += split_size
    x = torch.cat(chunks, dim=0)

    if head_dim == 1:
        # Shape transition: [h_global, b, s_local, d] -> [b, h_global, s_local, d]
        x = x.permute(1, 0, 2, 3).contiguous()
    else:  # head_dim == 2
        # Shape transition: [h_global, b, s_local, d] -> [b, s_local, h_global, d]
        x = x.permute(1, 2, 0, 3).contiguous()

    return x


def ring_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_impl: "AttentionImpl",
    is_causal: bool = False,
    dropout_p: float = 0.0,
):
    """
    Ring Attention implementation.

    This function implements Ring Attention, a strategy for distributed attention
    computation that reduces peak memory usage. It accepts a generic attention
    implementation (`attn_impl`) which is called by the underlying PyTorch
    distributed attention primitive.

    Args:
        query, key, value: The input tensors for attention.
        attn_impl: An instance of an attention implementation backend
                   (e.g., FlashAttentionImpl) whose `forward` method will be
                   used as the computational kernel.
        is_causal: Whether to apply causal masking.
        dropout_p: Dropout probability.
    """
    # torch.distributed.tensor.experimental._attention is not a public API,
    from torch.distributed.tensor.experimental._attention import (
        _templated_ring_attention,
    )

    ring_pg = get_sp_group().ring_group
    assert ring_pg is not None, "Ring process group is not initialized."

    # Ring attention primitives expect tensors in [B, H, S, D] layout.
    # We permute the inputs here.
    query = torch.permute(query, [0, 2, 1, 3]).contiguous()
    key = torch.permute(key, [0, 2, 1, 3]).contiguous()
    value = torch.permute(value, [0, 2, 1, 3]).contiguous()

    # Create an adapter function that matches the signature expected by
    # _templated_ring_attention. The `attn_impl` already has dropout and
    # causal settings configured during its initialization.

    # Note: Please be aware that Attention Backend and Ring Attention may require different QKV tensor shapes.
    # For example, FlashAttention expects the format to be BSHD.
    def attn_callable_adapter(q, k, v, *args, **kwargs):
        # We ignore the dropout_p and is_causal passed by _templated_ring_attention
        # and rely on the pre-configured attn_impl.
        # The `attn_metadata` is not available here, so we pass None.
        # This is a limitation we must accept when using this experimental API.
        q = torch.permute(q, [0, 2, 1, 3])
        k = torch.permute(k, [0, 2, 1, 3])
        v = torch.permute(v, [0, 2, 1, 3])
        # logger.warning(f"Warning: return_softmax_lse is only supported for FlashAttentionImpl")
        output, softmax_lse, *rest = attn_impl.forward(
            q,
            k,
            v,
            attn_metadata=None,
            return_softmax_lse=True,
        )
        output = torch.permute(output, [0, 2, 1, 3])
        return output, softmax_lse, *rest

    # Starting from torch 2.6.0, _templated_ring_attention expects an integer
    # segment_id for the attention function.
    use_segment_id = torch_release >= (2, 6)

    attn_kwargs = dict(
        op=attn_callable_adapter,
        dropout_p=dropout_p,
        is_causal=is_causal,
        query=query,
        key=key,
        value=value,
        group=ring_pg,  # https://github.com/pytorch/pytorch/blob/c907c778f42ba2fdaf25b733dd25baf9779c6a12/torch/distributed/tensor/experimental/_context_parallel/_attention.py#L309
    )

    if use_segment_id:
        # For torch >= 2.6, segment_id is required. The value '1' is a placeholder
        # as we are not using complex segmentation features.
        out, *_ = _templated_ring_attention(
            seq_dim=1,  # segment_id
            **attn_kwargs,
        )
    else:
        out, *_ = _templated_ring_attention(
            **attn_kwargs,
        )

    # Permute the output back to [B, S, H, D] layout.
    output = torch.permute(out, [0, 2, 1, 3])
    return output


# SGLANG_USP_ALLGATHER_V1
def _usp_allgather_input(x, seq_lens, head_dim):
    import torch.distributed as _dist
    world = _dist.get_world_size()
    rank = _dist.get_rank()
    flat = x.reshape(-1)
    # SGLANG_AG_BUF_CACHE_V1: 复用聚合缓冲, 避免每次交换走驱动级大块分配
    global _AG_BUF_CACHE
    try:
        _AG_BUF_CACHE
    except NameError:
        _AG_BUF_CACHE = {}
    _key = (world * flat.numel(), flat.dtype, str(flat.device))
    buf = _AG_BUF_CACHE.get(_key)
    if buf is None:
        buf = torch.empty(_key[0], dtype=flat.dtype, device=flat.device)
        _AG_BUF_CACHE[_key] = buf
    _dist.all_gather_into_tensor(buf, flat)
    if head_dim == 2:
        b, s_local, h, d = x.shape
        full = buf.view(world, b, s_local, h, d).permute(1, 2, 0, 3, 4).reshape(b, world * s_local, h, d)
        h_local = h // world
        return full[:, :, rank * h_local:(rank + 1) * h_local, :].contiguous()
    else:
        b, h, s_local, d = x.shape
        full = buf.view(world, b, s_local, h, d).permute(1, 3, 0, 2, 4).reshape(b, h, world * s_local, d)
        h_local = h // world
        return full[:, rank * h_local:(rank + 1) * h_local, :, :].contiguous()


def _usp_allgather_output(x, seq_lens, head_dim):
    import torch.distributed as _dist
    world = _dist.get_world_size()
    rank = _dist.get_rank()
    flat = x.reshape(-1)
    # SGLANG_AG_BUF_CACHE_V1: 复用聚合缓冲, 避免每次交换走驱动级大块分配
    global _AG_BUF_CACHE
    try:
        _AG_BUF_CACHE
    except NameError:
        _AG_BUF_CACHE = {}
    _key = (world * flat.numel(), flat.dtype, str(flat.device))
    buf = _AG_BUF_CACHE.get(_key)
    if buf is None:
        buf = torch.empty(_key[0], dtype=flat.dtype, device=flat.device)
        _AG_BUF_CACHE[_key] = buf
    _dist.all_gather_into_tensor(buf, flat)
    if head_dim == 2:
        b, s_global, h_local, d = x.shape
        h = h_local * world
        full = buf.view(world, b, s_global, h_local, d).permute(1, 2, 0, 3, 4).reshape(b, s_global, h, d)
        s_off = sum(seq_lens[:rank])
        s_local = seq_lens[rank]
        return full[:, s_off:s_off + s_local, :, :].contiguous()
    else:
        b, h_local, s_global, d = x.shape
        h = h_local * world
        full = buf.view(world, b, s_global, h_local, d).permute(1, 3, 0, 2, 4).reshape(b, h, s_global, d)
        s_off = sum(seq_lens[:rank])
        s_local = seq_lens[rank]
        return full[:, :, s_off:s_off + s_local, :].contiguous()
