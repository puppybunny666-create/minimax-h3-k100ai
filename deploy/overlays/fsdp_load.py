# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0

# Adapted from torchtune
# Copyright 2024 The TorchTune Authors.
# Copyright 2025 The sglang-diffusion Authors.

from collections import Counter, defaultdict
from collections.abc import Callable, Generator
from itertools import chain
from typing import Any

import torch
from torch import nn
from torch.distributed import DeviceMesh, init_device_mesh
from torch.distributed._tensor import distribute_tensor
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    FSDPModule,
    MixedPrecisionPolicy,
    fully_shard,
)
from torch.nn.modules.module import _IncompatibleKeys

from sglang.multimodal_gen.configs.models.fsdp import is_module_list_entry_in
from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod
from sglang.multimodal_gen.runtime.layers.quantization.bitsandbytes import (
    attach_bitsandbytes_4bit_quant_states,
    build_bitsandbytes_4bit_quant_states,
    split_bitsandbytes_4bit_state,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    get_param_names_mapping,
    hf_to_custom_state_dict,
    set_default_torch_dtype,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    safetensors_weights_iterator,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.utils import set_mixed_precision_policy
from sglang.srt.utils import is_npu

_is_npu = is_npu()

logger = init_logger(__name__)

_QUANTIZED_DTYPES = (
    torch.uint8,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.int8,
)
_DTYPE_MISMATCH_EXAMPLE_LIMIT = 3

# PATCH(local-slice-no-collective): see _distribute_no_collective below.


def _distribute_no_collective(
    full_tensor: torch.Tensor, meta_sharded_param: torch.Tensor
) -> torch.Tensor:
    """Local-only equivalent of distribute_tensor() for a replicated input.

    Every rank streams the SAME full checkpoint tensor, so the root-scatter
    inside torch's distribute_tensor() is redundant communication and
    deadlocks on the 8-rank K100/RCCL stack during weight loading (all ranks
    block forever in kfd_wait_on_events). Slicing this rank's own chunk is
    bit-identical and needs no communication. Uneven shard dims or
    unexpected placements fall back to the stock distribute_tensor().
    """
    from torch.distributed.tensor import DTensor, Replicate, Shard

    mesh = meta_sharded_param.device_mesh
    placements = meta_sharded_param.placements
    shard_dims = [
        (i, p) for i, p in enumerate(placements) if isinstance(p, Shard)
    ]
    if isinstance(meta_sharded_param, DTensor) and len(shard_dims) == 1:
        mesh_dim, placement = shard_dims[0]
        dim = placement.dim
        num_chunks = mesh.size(mesh_dim=mesh_dim)
        coordinate = mesh.get_coordinate()
        if (
            coordinate is not None
            and num_chunks > 1
            and full_tensor.size(dim) % num_chunks == 0
            and all(
                isinstance(p, Replicate)
                for i, p in enumerate(placements)
                if i != mesh_dim
            )
        ):
            # PATCH(local-slice-v2): chunk() returns a VIEW into the full
            # tensor; .contiguous() is a no-op on dim-0 chunks, so the shard
            # would keep the whole full tensor's storage alive (8x62GB pinned
            # on GPU). .clone() forces an owned compact copy.
            local = full_tensor.chunk(num_chunks, dim=dim)[coordinate[mesh_dim]].clone()
            return DTensor.from_local(
                local,
                mesh,
                placements,
                run_check=False,
                shape=full_tensor.shape,
                stride=full_tensor.stride(),
            )
        logger.warning(
            "local-slice fallback to collective distribute_tensor for %s "
            "(placements=%s, shape=%s)",
            getattr(meta_sharded_param, "_local_tensor", meta_sharded_param),
            placements,
            tuple(full_tensor.shape),
        )
    return distribute_tensor(full_tensor, mesh, placements)


def _is_bitsandbytes_quant_config(quant_config: Any | None) -> bool:
    if quant_config is None:
        return False
    quant_name_getter = getattr(type(quant_config), "get_name", None)
    return bool(callable(quant_name_getter) and quant_name_getter() == "bitsandbytes")


def _format_dtype_mismatch_summary(
    mismatch_counts: Counter[tuple[torch.dtype, torch.dtype]],
    mismatch_examples: dict[tuple[torch.dtype, torch.dtype], list[str]],
) -> str:
    parts: list[str] = []
    for (checkpoint_dtype, target_dtype), count in mismatch_counts.items():
        examples = mismatch_examples[(checkpoint_dtype, target_dtype)]
        part = f"{checkpoint_dtype}->{target_dtype} x{count}"
        if examples:
            part += f" (e.g. {', '.join(examples)})"
        parts.append(part)
    return "; ".join(parts)


def _make_param_like(
    actual_param: torch.nn.Parameter, tensor: torch.Tensor
) -> torch.nn.Parameter:
    cls = actual_param.__class__
    # nn.Parameter defaults to requires_grad=True, which is illegal for non-floating/complex dtypes (e.g., int8/FP8
    # quantized weights).
    try:
        new_param = cls.__new__(cls, tensor, requires_grad=False)
    except TypeError:
        try:
            new_param = cls.__new__(cls, tensor)
        except TypeError:
            new_param = nn.Parameter(tensor, requires_grad=False)
    new_param.__dict__.update(actual_param.__dict__)
    new_param.requires_grad = False
    return new_param


def _get_param_for_weight_loading(
    model: torch.nn.Module,
    param_dict: dict[str, torch.nn.Parameter],
    param_name: str,
) -> torch.nn.Parameter | None:
    actual_param = param_dict.get(param_name)
    if actual_param is not None and getattr(actual_param, "weight_loader", None):
        return actual_param

    pre_fsdp_weight_loader_params = getattr(model, "_pre_fsdp_weight_loader_params", {})
    pre_fsdp_param = pre_fsdp_weight_loader_params.get(param_name)
    if pre_fsdp_param is not None:
        return pre_fsdp_param

    return actual_param


def _make_class_name_shard_condition(class_names: set[str]):
    def shard_condition(n: str, m: nn.Module) -> bool:
        return type(m).__name__ in class_names

    return shard_condition


def _is_common_numbered_block(n: str, m: nn.Module) -> bool:
    return is_module_list_entry_in(
        n,
        (
            "blocks",
            "layers",
            "double_blocks",
            "single_blocks",
            "refiner_blocks",
            "noise_refiner",
            "context_refiner",
            "transformer_blocks",
            "single_transformer_blocks",
        ),
    )


def _resolve_fsdp_shard_conditions(
    model: torch.nn.Module,
    fsdp_shard_conditions: list[Callable[[str, nn.Module], bool]] | None,
) -> tuple[list[Callable[[str, nn.Module], bool]], str]:
    if fsdp_shard_conditions:
        return fsdp_shard_conditions, "explicit"

    block_class_names = set(getattr(model, "_repeated_blocks", []) or [])
    block_class_names.update(getattr(model, "_no_split_modules", []) or [])
    if block_class_names:
        return [_make_class_name_shard_condition(block_class_names)], "block-class"

    return [_is_common_numbered_block], "common-numbered-block"


def _maybe_dequantize_fp8(
    full_tensor: torch.Tensor,
    target_dtype: torch.dtype,
    target_param_name: str,
    param_sd: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Auto-dequantize an FP8 checkpoint weight when the model parameter expects a higher-precision type.

    Some modules (e.g. AdaLayerNormZero) don't accept quant_config, so their
    parameters remain in higher precision even when the checkpoint stores FP8
    weights.  In that case we multiply by the per-tensor weight_scale to
    recover the original unquantized value.
    """
    if not (
        full_tensor.dtype == torch.float8_e4m3fn and target_dtype != torch.float8_e4m3fn
    ):
        return full_tensor

    scale_key = target_param_name.rsplit(".", 1)[0] + ".weight_scale"
    scale_tensor = param_sd.get(scale_key)
    if scale_tensor is not None:
        full_tensor = full_tensor.to(torch.float32) * scale_tensor.float()
        logger.debug(
            "Auto-dequantized FP8 weight %s using %s",
            target_param_name,
            scale_key,
        )
    return full_tensor


# TODO(PY): add compile option
def maybe_load_fsdp_model(
    model_cls: type[nn.Module],
    init_params: dict[str, Any],
    weight_dir_list: list[str],
    device: torch.device,
    hsdp_replicate_dim: int,
    hsdp_shard_dim: int,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype,
    cpu_offload: bool = False,
    fsdp_inference: bool = False,
    output_dtype: torch.dtype | None = None,
    pin_cpu_memory: bool = True,
    strict: bool = True,
) -> torch.nn.Module:
    """Load a model with optional FSDP (Fully Sharded Data Parallel) support.

    Args:
        param_dtype: Data type for model parameters, also used for:
            - Model initialization context (set_default_torch_dtype)
            - FSDP mixed precision policy
            - Weight loading and casting
        reduce_dtype: Data type for gradient reduction in FSDP mixed precision.
        strict: If True, enforce strict state dict loading (all keys must match).
    """
    # NOTE(will): cast_forward_inputs=True shouldn't be needed as we are
    # manually casting the inputs to the model
    default_torch_dtype = param_dtype if param_dtype else torch.bfloat16
    if getattr(model_cls, "_fsdp_mixed_dtype_params", False):
        # The model constructs parameters with per-module dtypes (e.g. fp32
        # adaln/patch_proj/final layers among bf16 blocks). A uniform
        # param_dtype policy would silently cast the fp32 params to bf16 at
        # all-gather time, breaking the model's precision contract while
        # post-load dtype validation still passes on the sharded params.
        # param_dtype=None keeps each parameter's own dtype for compute.
        mp_policy = MixedPrecisionPolicy(None, None, None, cast_forward_inputs=False)
        policy_param_dtype = None
    else:
        mp_policy = MixedPrecisionPolicy(
            default_torch_dtype, reduce_dtype, output_dtype, cast_forward_inputs=False
        )
        policy_param_dtype = default_torch_dtype

    set_mixed_precision_policy(
        param_dtype=policy_param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=output_dtype,
        mp_policy=mp_policy,
    )

    with set_default_torch_dtype(default_torch_dtype), torch.device("meta"):
        model = model_cls(**init_params)

    # Check if we should use FSDP
    use_fsdp = fsdp_inference

    # Disable FSDP for MPS as it's not compatible
    if current_platform.is_mps():
        use_fsdp = False
        logger.info("Disabling FSDP for MPS platform as it's not compatible")

    if use_fsdp:
        model._pre_fsdp_weight_loader_params = {
            n: p
            for n, p in model.named_parameters()
            if getattr(p, "weight_loader", None)
        }
        world_size = hsdp_replicate_dim * hsdp_shard_dim
        if not fsdp_inference:
            hsdp_replicate_dim = world_size
            hsdp_shard_dim = 1

        device_mesh = init_device_mesh(
            current_platform.device_type,
            # (Replicate(), Shard(dim=0))
            mesh_shape=(hsdp_replicate_dim, hsdp_shard_dim),
            mesh_dim_names=("replicate", "shard"),
        )
        shard_model(
            model,
            cpu_offload=cpu_offload,
            reshard_after_forward=True,
            mp_policy=mp_policy,
            mesh=device_mesh,
            fsdp_shard_conditions=getattr(model, "_fsdp_shard_conditions", None),
            pin_cpu_memory=pin_cpu_memory,
        )

    param_names_mapping_fn = get_param_names_mapping(model.param_names_mapping)
    weight_iterator = safetensors_weights_iterator(weight_dir_list)
    preprocess_loaded_state_dict = getattr(model, "preprocess_loaded_state_dict", None)
    if preprocess_loaded_state_dict is not None:
        weight_iterator = preprocess_loaded_state_dict(weight_iterator)
    bnb_quant_states = None
    if _is_bitsandbytes_quant_config(init_params.get("quant_config")):
        normal_weights, raw_quant_state = split_bitsandbytes_4bit_state(weight_iterator)
        bnb_quant_states = build_bitsandbytes_4bit_quant_states(
            [name for name, _ in normal_weights],
            raw_quant_state,
            device,
            param_names_mapping_fn,
        )
        weight_iterator = iter(normal_weights)
    load_model_from_full_model_state_dict(
        model,
        weight_iterator,
        device,
        param_dtype,
        strict=strict,
        cpu_offload=cpu_offload,
        param_names_mapping=param_names_mapping_fn,
    )
    if bnb_quant_states:
        attach_bitsandbytes_4bit_quant_states(
            dict(model.named_parameters()), bnb_quant_states
        )

    for _, module in model.named_modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None and hasattr(
            quant_method, "process_weights_after_loading"
        ):
            if _is_npu and not isinstance(quant_method, UnquantizedLinearMethod):
                # Activate the NZ format for storing weights,
                # which is a specific optimization for Ascend NPU
                torch.npu.config.allow_internal_format = True
            quant_method.process_weights_after_loading(module)
            if _is_npu:
                torch.npu.empty_cache()
    model.post_load_weights()

    for n, p in chain(model.named_parameters(), model.named_buffers()):
        if p.is_meta:
            raise RuntimeError(f"Unexpected param or buffer {n} on meta device.")
        # Avoid unintended computation graph accumulation during inference
        if isinstance(p, torch.nn.Parameter):
            p.requires_grad = False

    # PATCH(alloc-warmup): the DCU driver stalls for minutes on the first
    # fresh-size hipMalloc issued while multi-card compute is in flight (seen
    # as the USP exchange scratch hang). Warm the caching allocator with large
    # blocks now, while the device is idle, so runtime allocations are served
    # by splitting cached blocks instead of fresh hipMalloc; and pre-create
    # the ulysses SP communicator with a tiny all_gather so RCCL's internal
    # buffers are also allocated early.
    try:
        _dev = device
        for _mib in (64, 256, 1024, 2048):
            _blk = torch.empty(_mib * 1024 * 1024, dtype=torch.uint8, device=_dev)
            del _blk
        torch.cuda.synchronize(_dev)
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_sp_group,
        )

        _pg = torch.distributed.group.WORLD
        if _pg is not None and torch.distributed.get_world_size(_pg) > 1:
            _w = torch.distributed.get_world_size(_pg)
            _tiny = torch.zeros(8, dtype=torch.bfloat16, device=_dev)
            _recv = [torch.empty_like(_tiny) for _ in range(_w)]
            torch.distributed.all_gather(_recv, _tiny, group=_pg)
            torch.cuda.synchronize(_dev)
            # PATCH(comm-size-warmup): RCCL lazily allocates protocol/staging
            # buffers per operation size; the first production-sized USP
            # exchange deadlocked on-device. Ramp the communicator through
            # growing all_gather_into_tensor sizes NOW, while the GPU is idle.
            from sglang.multimodal_gen.runtime.layers.usp import (
                get_exchange_stream as _get_exch_stream,
            )

            _es = _get_exch_stream()
            _cur0 = torch.cuda.current_stream()
            _es.wait_stream(_cur0)
            with torch.cuda.stream(_es):
                for _nelem in (1024, 65536, 1 << 20, 4 << 20, 8 << 20, 17 << 20, 34 << 20, 64 << 20):
                    _x = torch.zeros(_nelem, dtype=torch.bfloat16, device=_dev)
                    _flat = torch.empty(_nelem * _w, dtype=torch.bfloat16, device=_dev)
                    torch.distributed.all_gather_into_tensor(_flat, _x, group=_pg)
                    torch.cuda.synchronize(_dev)
                    del _x, _flat
            _cur0.wait_stream(_es)
            torch.cuda.synchronize(_dev)
        # PATCH(usp-scratch-prealloc): persistent USP exchange scratch so the
        # exchange path never hipMallocs mid-compute (DCU driver deadlock).
        from sglang.multimodal_gen.runtime.layers import usp as _usp

        if hasattr(_usp, "prealloc_exchange_scratch"):
            _usp.prealloc_exchange_scratch(2 * 1024**3, device=str(device))
        logger.info("alloc-warmup done (blocks + ulysses communicator + usp scratch)")
    except Exception as _exc:  # warm-up must never break model loading
        logger.warning("alloc-warmup skipped: %s", _exc)


    # SGLANG_FSDP_LITE_V1
    try:
        import os as _os_lite2
        if _os_lite2.environ.get("SGLANG_MM_FSDP_LITE") == "1":
            _install_fsdp_lite(model, device)
    except Exception as _e:
        logger.warning("fsdp-lite install failed: %s", _e)
        # SGLANG_LITE_FAILED_PROBE_V1
        import os as _os_lfp

        if _os_lfp.environ.get("SGLANG_MM_IDPROBE") == "1":
            import traceback as _tb

            _tb.print_exc()
            print(f"[lite-failed] err={_e!r}", flush=True)

    # SGLANG_ARENA_V1
    try:
        import os as _os_arena
        _arena_gb = int(_os_arena.environ.get("SGLANG_MM_ARENA_GB", "16"))
    except ValueError:
        _arena_gb = 16
    try:
        import torch.distributed as _dist_arena
        if _dist_arena.is_initialized() and _dist_arena.get_rank() == 0:
            _arena_gb = min(_arena_gb, int(_os_arena.environ.get("SGLANG_MM_ARENA_GB_RANK0", "4")))
    except Exception:
        pass
    if _arena_gb > 0:
        _dev_arena = device if isinstance(device, torch.device) else torch.device(device)
        if _dev_arena.type == "cuda" or str(_dev_arena).startswith("cuda"):
            _arena_tensors = []
            try:
                _chunk = torch.empty(int(_arena_gb * (1024 ** 3) // 2),
                                     dtype=torch.bfloat16, device=_dev_arena)
                _arena_tensors.append(_chunk)
            except Exception as _e:
                logger.warning("arena chunk alloc failed: %s", _e)
            for _ntok in (1024, 4096, 16384, 65536, 131072, 262144):
                try:
                    _t = torch.empty(_ntok, 5376, dtype=torch.bfloat16, device=_dev_arena)
                    _t.zero_()
                    _arena_tensors.append(_t)
                except Exception:
                    pass
            # SGLANG_ARENA_EXPORT_V1
            try:
                import torch.distributed.fsdp._fully_shard._fsdp_collectives as _fc
                _fc._SGL_FSDP_BACKING = _arena_tensors[0].view(-1)
                logger.info("arena backing exported to FSDP pools (%s elems)", _fc._SGL_FSDP_BACKING.numel())
            except Exception as _e:
                logger.warning("arena export failed: %s", _e)
            del _arena_tensors
            torch.cuda.synchronize(_dev_arena)
            logger.info("alloc arena pre-touched on default stream (%s GB + activation ladder)", _arena_gb)
        # SGLANG_AG_PREWARM_V1
        try:
            import torch.distributed as _dist_pw
            if _dist_pw.is_initialized():
                _world = _dist_pw.get_world_size()
                _h, _d = 56, 128
                from sglang.multimodal_gen.runtime.layers import usp as _usp_mod
                if not hasattr(_usp_mod, "_AG_BUF_CACHE"):
                    _usp_mod._AG_BUF_CACHE = {}
                for _s_total in (37760, 18880, 9440):
                    if _s_total % _world:
                        continue
                    _n = _s_total * _h * _d  # world*s_local*h*d == s_total*h*d
                    _k = (_n, torch.bfloat16, str(_dev_arena))
                    if _k not in _usp_mod._AG_BUF_CACHE:
                        _usp_mod._AG_BUF_CACHE[_k] = torch.empty(
                            _n, dtype=torch.bfloat16, device=_dev_arena)
                logger.info("USP exchange buffers pre-warmed (%s sizes)", len(_usp_mod._AG_BUF_CACHE))
            # SGLANG_FSDP_PREWARM_V1
            try:
                import torch.distributed.fsdp._fully_shard._fsdp_collectives as _fc
                _cache = _fc.__dict__.get("_SGL_FSDP_BUF_CACHE")
                _world_pw = 1
                import torch.distributed as _dist_pw2
                if _dist_pw2.is_initialized():
                    _world_pw = _dist_pw2.get_world_size()
                _n_groups = 0
                for _m in model.modules():
                    _st = getattr(_m, "_fsdp_state", None)
                    if _st is None:
                        continue
                    _grp = getattr(_st, "_fsdp_param_group", None)
                    if _grp is None:
                        continue
                    _params = getattr(_grp, "fsdp_params", None)
                    if not _params:
                        continue
                    _sharded = [getattr(p, "sharded_param", None) for p in _params]
                    _sharded = [p for p in _sharded if p is not None]
                    if not _sharded:
                        continue
                    _total_sharded = sum(p.numel() for p in _sharded)
                    _full = _total_sharded * _world_pw
                    _p0 = _sharded[0]
                    _k = ((_full,), _p0.dtype, str(_p0.device))
                    if _cache is not None and _k not in _cache:
                        _cache[_k] = torch.empty(_full, dtype=_p0.dtype, device=_p0.device)
                        _n_groups += 1
                logger.info("FSDP alloc cache pre-warmed %s groups", _n_groups)
            except Exception as _e:
                logger.warning("fsdp alloc prewarm failed: %s", _e)
        except Exception as _e:
            logger.warning("ag prewarm failed: %s", _e)

    return model


# SGLANG_FSDP_LITE_V3b
def _lite_shard_module(m, mesh):
    """FSDP-lite: 把模块(含全部子模块)浮点参数 meta 缩成本 rank 的 dim-0 分片 DTensor.

    与 fully_shard 的参数形状语义一致(dim-0 均分), 使 loader 走 device_mesh
    分支(_distribute_no_collective 本地切片, 无集合通信). 不可整除的参数保持
    复制; 已是 DTensor 的参数跳过(嵌套组重复命中).
    """
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate, Shard

    if dist.get_world_size() <= 1:
        return
    if mesh is None:
        mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    shard_dim = mesh.ndim - 1
    num_chunks = mesh.size(mesh_dim=shard_dim)
    coord = mesh.get_coordinate()
    if coord is None or num_chunks <= 1:
        return
    placements = [Replicate() for _ in range(mesh.ndim - 1)] + [Shard(0)]
    kept = 0
    replaced = 0
    for sub in m.modules():
        for name, p in list(sub.named_parameters(recurse=False)):
            if not p.is_floating_point():
                continue
            if isinstance(p.data, DTensor):
                continue
            S = tuple(p.data.shape)
            if S[0] % num_chunks != 0:
                kept += 1
                continue
            local = torch.empty(
                (S[0] // num_chunks,) + S[1:], dtype=p.dtype, device=p.device
            )
            dt = DTensor.from_local(
                local,
                mesh,
                placements,
                run_check=False,
                shape=torch.Size(S),
                stride=p.data.stride(),
            )
            new_p = torch.nn.Parameter(dt, requires_grad=p.requires_grad)
            for k, v in p.__dict__.items():
                if not k.startswith("_"):
                    setattr(new_p, k, v)
            sub._parameters[name] = new_p
            replaced += 1
    if kept:
        logger.warning(
            "fsdp-lite: %d params kept replicated in %s", kept, type(m).__name__
        )
    return replaced


def shard_model(
    model,
    *,
    cpu_offload: bool,
    reshard_after_forward: bool = True,
    mp_policy: MixedPrecisionPolicy | None = MixedPrecisionPolicy(),  # noqa
    mesh: DeviceMesh | None = None,
    fsdp_shard_conditions: list[Callable[[str, nn.Module], bool]] | None = None,
    pin_cpu_memory: bool = True,
) -> None:
    """
    Utility to shard a model with FSDP using the PyTorch Distributed fully_shard API.

    This method will over the model's named modules from the bottom-up and apply shard modules
    based on whether they meet any of the criteria from shard_conditions.

    Args:
        model (TransformerDecoder): Model to shard with FSDP.
        cpu_offload (bool): If set to True, FSDP will offload parameters, gradients, and optimizer
            states to CPU.
        reshard_after_forward (bool): Whether to reshard parameters and buffers after
            the forward pass. Setting this to True corresponds to the FULL_SHARD sharding strategy
            from FSDP1, while setting it to False corresponds to the SHARD_GRAD_OP sharding strategy.
        mesh (Optional[DeviceMesh]): Device mesh to use for FSDP sharding under multiple parallelism.
            Default to None.
        fsdp_shard_conditions (List[Callable[[str, nn.Module], bool]]): A list of functions to determine
            which modules to shard with FSDP.
        pin_cpu_memory (bool): If set to True, FSDP will pin the CPU memory of the offloaded parameters.

    """
    fsdp_shard_conditions, condition_source = _resolve_fsdp_shard_conditions(
        model, fsdp_shard_conditions
    )
    if condition_source != "explicit":
        logger.warning(
            "Using %s FSDP shard condition fallback for %s",
            condition_source,
            type(model).__name__,
        )

    fsdp_kwargs = {
        "reshard_after_forward": reshard_after_forward,
        "mesh": mesh,
        "mp_policy": mp_policy,
    }
    if cpu_offload:
        fsdp_kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=pin_cpu_memory)

    # iterating in reverse to start with
    # lowest-level modules first
    num_layers_sharded = 0
    # SGLANG_FSDP_LITE_V1-gate
    import os as _os_lite
    _lite = _os_lite.environ.get("SGLANG_MM_FSDP_LITE") == "1"
    # TODO(will): don't reshard after forward for the last layer to save on the
    # all-gather that will immediately happen Shard the model with FSDP,
    for n, m in reversed(list(model.named_modules())):
        if any([shard_condition(n, m) for shard_condition in fsdp_shard_conditions]):  # type: ignore
            if not _lite:
                fully_shard(m, **fsdp_kwargs)
            else:
                _lite_shard_module(m, mesh)
            num_layers_sharded += 1

    if num_layers_sharded == 0:
        raise ValueError(
            f"No layer modules were sharded in {type(model).__name__}. "
            f"FSDP shard condition source: {condition_source}."
        )

    # Finally shard the entire model to account for any stragglers
    if not _lite:
        fully_shard(model, **fsdp_kwargs)
    logger.info(
        "Applied FSDP to %d submodules in %s using %s shard conditions",
        num_layers_sharded,
        type(model).__name__,
        condition_source,
    )


# TODO(mick): need refactor, to move out checkpoint-specific adjustments
def load_model_from_full_model_state_dict(
    model: FSDPModule | torch.nn.Module,
    full_sd_iterator: Generator[tuple[str, torch.Tensor], None, None],
    device: torch.device,
    param_dtype: torch.dtype | None,
    strict: bool = False,
    cpu_offload: bool = False,
    param_names_mapping: Callable[[str], tuple[str, Any, Any]] | None = None,
) -> _IncompatibleKeys:
    """
    STREAMING variant: consume the safetensors generator one tensor at a time,
    shard each parameter into GPU and drop it immediately, instead of
    materializing the full state dict in host RAM (which blows up to
    num_ranks x model_size for FSDP). Peak host RAM = size of one tensor.
    """
    meta_sd = model.state_dict()
    param_dict = dict(model.named_parameters())
    valid_target_names = set(meta_sd.keys())
    if param_names_mapping is None:
        param_names_mapping = lambda n: (n, None, None)  # noqa: E731
    is_fsdp_model = isinstance(model, FSDPModule) or any(
        hasattr(p, "device_mesh") for p in meta_sd.values()
    )
    sharded_sd = {}
    skipped_checkpoint_keys: list[str] = []
    reverse_param_names_mapping = {}
    non_quantized_dtype_mismatch_counts: Counter[tuple[torch.dtype, torch.dtype]] = (
        Counter()
    )
    non_quantized_dtype_mismatch_examples: dict[
        tuple[torch.dtype, torch.dtype], list[str]
    ] = defaultdict(list)
    quantized_dtype_mismatch_counts: Counter[tuple[torch.dtype, torch.dtype]] = (
        Counter()
    )
    quantized_dtype_mismatch_examples: dict[
        tuple[torch.dtype, torch.dtype], list[str]
    ] = defaultdict(list)
    # small buffer for merge params + dtype dedup bookkeeping (not full dict)
    to_merge_params: dict[str, dict[int, torch.Tensor]] = defaultdict(dict)
    seen_dtypes: dict[str, torch.dtype] = {}

    # SGLANG_MEMTRACE_V1
    _mt_state = {"n": 0}

    def _mt_log(name, t):
        import os as _os
        if _os.environ.get("SGLANG_MM_MEMTRACE") != "1":
            return
        import torch as _t
        _mt_state["n"] += 1
        if _mt_state["n"] % 100 == 0:
            _a = _t.cuda.memory_allocated() / 2**30
            _r = _t.cuda.memory_reserved() / 2**30
            print(f"[memtrace] n={_mt_state['n']} alloc={_a:.2f}G resv={_r:.2f}G frag={_r - _a:.2f}G {str(name)[:60]}", flush=True)

    def _do_shard(target_param_name: str, full_tensor: torch.Tensor) -> None:
        _mt_log(target_param_name, full_tensor)
        meta_sharded_param = meta_sd.get(target_param_name)
        if meta_sharded_param is None:
            if strict or is_fsdp_model:
                raise ValueError(
                    f"Parameter {target_param_name} not found in custom model state dict. The hf to custom mapping may be incorrect."
                )
            else:
                skipped_checkpoint_keys.append(target_param_name)
                return
        if meta_sharded_param is None:
            target_dtype = full_tensor.dtype
        else:
            target_dtype = meta_sharded_param.dtype
        full_tensor = _maybe_dequantize_fp8(
            full_tensor, target_dtype, target_param_name, to_merge_params
        )
        if full_tensor.dtype != target_dtype:
            mismatch_key = (full_tensor.dtype, target_dtype)
            if (
                full_tensor.dtype in _QUANTIZED_DTYPES
                or target_dtype in _QUANTIZED_DTYPES
            ):
                quantized_dtype_mismatch_counts[mismatch_key] += 1
                if (
                    len(quantized_dtype_mismatch_examples[mismatch_key])
                    < _DTYPE_MISMATCH_EXAMPLE_LIMIT
                ):
                    quantized_dtype_mismatch_examples[mismatch_key].append(
                        target_param_name
                    )
            else:
                non_quantized_dtype_mismatch_counts[mismatch_key] += 1
                if (
                    len(non_quantized_dtype_mismatch_examples[mismatch_key])
                    < _DTYPE_MISMATCH_EXAMPLE_LIMIT
                ):
                    non_quantized_dtype_mismatch_examples[mismatch_key].append(
                        target_param_name
                    )
        if not hasattr(meta_sharded_param, "device_mesh"):
            full_tensor = full_tensor.to(device=device, dtype=target_dtype)
            actual_param = _get_param_for_weight_loading(
                model, param_dict, target_param_name
            )
            weight_loader = (
                getattr(actual_param, "weight_loader", None)
                if actual_param is not None
                else None
            )
            if weight_loader is not None:
                assert actual_param is not None
                sharded_tensor = torch.empty_like(
                    meta_sharded_param, device=device, dtype=target_dtype
                )
                requires_grad = getattr(meta_sharded_param, "requires_grad", False)
                temp_param = _make_param_like(actual_param, sharded_tensor)
                if not (
                    sharded_tensor.is_floating_point() or sharded_tensor.is_complex()
                ):
                    requires_grad = False
                temp_param.requires_grad = requires_grad
                try:
                    weight_loader(temp_param, full_tensor)
                except AssertionError as exc:
                    raise AssertionError(
                        "Failed to shard/load parameter "
                        f"{target_param_name}: full_tensor.shape={tuple(full_tensor.shape)}, "
                        f"meta_sharded_param.shape={tuple(meta_sharded_param.shape)}, "
                        f"temp_param.shape={tuple(temp_param.shape)}, "
                        f"param_cls={type(actual_param).__name__}"
                    ) from exc
                sharded_tensor = temp_param.data
            else:
                sharded_tensor = full_tensor
            if cpu_offload and not is_fsdp_model:
                sharded_tensor = sharded_tensor.cpu()
        else:
            full_tensor = full_tensor.to(device=device, dtype=target_dtype)
            actual_param = _get_param_for_weight_loading(
                model, param_dict, target_param_name
            )
            weight_loader = (
                getattr(actual_param, "weight_loader", None)
                if actual_param is not None
                else None
            )
            # SGLANG_LITE_DIRECT_V1: lite 下形状一致时直装, 绕过 TP 拼装
            # SGLANG_FIX_QKV_DIRECT_V1: 直装会绕过 weight_loader 里的
            # grouped-qkv 重排(MiniMax-H3 checkpoint 是按头分组布局), 曾导致
            # q/k/v 切分错乱(灰暗糊根因). 改为显式 opt-in, 默认走 weight_loader.
            import os as _os_dl
            _direct = (
                _os_dl.environ.get("SGLANG_MM_LITE_RAW_DIRECT") == "1"
                and weight_loader is not None
                and tuple(full_tensor.shape) == tuple(meta_sharded_param.shape)
            )
            if weight_loader is not None and not _direct:
                assert actual_param is not None
                tp_sharded_tensor = torch.empty(
                    tuple(actual_param.shape),
                    device=device,
                    dtype=target_dtype,
                )
                temp_param = _make_param_like(actual_param, tp_sharded_tensor)
                if not (
                    tp_sharded_tensor.is_floating_point()
                    or tp_sharded_tensor.is_complex()
                ):
                    temp_param.requires_grad = False
                try:
                    weight_loader(temp_param, full_tensor)
                except AssertionError as exc:
                    raise AssertionError(
                        "Failed to TP-shard/load FSDP parameter "
                        f"{target_param_name}: full_tensor.shape={tuple(full_tensor.shape)}, "
                        f"meta_sharded_param.shape={tuple(meta_sharded_param.shape)}, "
                        f"temp_param.shape={tuple(temp_param.shape)}, "
                        f"param_cls={type(actual_param).__name__}"
                    ) from exc
                full_tensor = temp_param.data
            sharded_tensor = _distribute_no_collective(
                full_tensor, meta_sharded_param
            )
            if cpu_offload:
                sharded_tensor = sharded_tensor.to("cpu")
        actual_param = param_dict.get(target_param_name)
        if actual_param is not None:
            sharded_sd[target_param_name] = _make_param_like(
                actual_param, sharded_tensor
            )
        else:
            sharded_sd[target_param_name] = nn.Parameter(
                sharded_tensor, requires_grad=False
            )
        del sharded_tensor

    # STREAMING LOOP: one tensor at a time, shard and drop.
    for source_param_name, full_tensor in full_sd_iterator:
        target_param_name, merge_index, num_params_to_merge = param_names_mapping(
            source_param_name
        )
        if (
            valid_target_names is not None
            and target_param_name != source_param_name
            and source_param_name in valid_target_names
            and target_param_name not in valid_target_names
        ):
            target_param_name = source_param_name
            merge_index = None
            num_params_to_merge = None
        if target_param_name == "" or target_param_name is None:
            continue
        reverse_param_names_mapping[target_param_name] = (
            source_param_name,
            merge_index,
            num_params_to_merge,
        )
        if merge_index is not None:
            to_merge_params[target_param_name][merge_index] = full_tensor
            if len(to_merge_params[target_param_name]) == num_params_to_merge:
                sorted_tensors = [
                    to_merge_params[target_param_name][i]
                    for i in range(num_params_to_merge)
                ]
                full_tensor = torch.cat(sorted_tensors, dim=0)
                del to_merge_params[target_param_name]
            else:
                continue
        existing_dtype = seen_dtypes.get(target_param_name)
        if existing_dtype is not None and existing_dtype != full_tensor.dtype:
            existing_is_quantized = existing_dtype in _QUANTIZED_DTYPES
            current_is_quantized = full_tensor.dtype in _QUANTIZED_DTYPES
            if existing_is_quantized and not current_is_quantized:
                del full_tensor
                continue
            if current_is_quantized and not existing_is_quantized:
                logger.debug(
                    "Replacing non-quantized duplicate for %s: existing=%s new=%s",
                    target_param_name,
                    existing_dtype,
                    full_tensor.dtype,
                )
        seen_dtypes[target_param_name] = full_tensor.dtype
        _do_shard(target_param_name, full_tensor)
        del full_tensor

    model.reverse_param_names_mapping = reverse_param_names_mapping
    if non_quantized_dtype_mismatch_counts:
        logger.debug(
            "Casting checkpoint tensors to target dtype during load: %s",
            _format_dtype_mismatch_summary(
                non_quantized_dtype_mismatch_counts,
                non_quantized_dtype_mismatch_examples,
            ),
            main_process_only=True,
            local_main_process_only=True,
        )
    if quantized_dtype_mismatch_counts:
        logger.warning(
            "Dtype mismatches detected for quantized parameters during load: %s",
            _format_dtype_mismatch_summary(
                quantized_dtype_mismatch_counts,
                quantized_dtype_mismatch_examples,
            ),
            main_process_only=True,
            local_main_process_only=True,
        )
    if skipped_checkpoint_keys:
        logger.warning(
            "Checkpoint keys not loaded (no matching model parameter) %s",
            (
                skipped_checkpoint_keys[:20]
                if len(skipped_checkpoint_keys) > 20
                else skipped_checkpoint_keys
            ),
        )
        if len(skipped_checkpoint_keys) > 20:
            logger.warning(
                "... and %d more skipped keys.",
                len(skipped_checkpoint_keys) - 20,
            )
    # parameters in nn.Module that doesn't exist in safetensor files
    unused_keys = set(meta_sd.keys()) - set(sharded_sd.keys())
    if unused_keys:
        logger.warning("Found unloaded parameters in meta state dict: %s", unused_keys)
    LEGACY_ALLOWED_NEW_PARAM_PATTERNS = [
        "gate_compress",
        "wcscales",
        "wtscale",
        "input_scale",
        "weight_scale",
        "bias",
        "norm_q",
        "norm_k",
        "weight_scale",
    ]
    for new_param_name in unused_keys:
        meta_sharded_param = meta_sd.get(new_param_name)
        meta_sharded_param_dtype = meta_sharded_param.dtype
        actual_param = param_dict.get(new_param_name)
        missing_param_init = (
            getattr(actual_param, "missing_param_init", None)
            if actual_param is not None
            else None
        )
        if missing_param_init == "error":
            raise ValueError(
                f"Required checkpoint parameter '{new_param_name}' was not loaded. "
                "This usually indicates a checkpoint/model-arch mismatch or a "
                "broken weight-name mapping."
            )
        if missing_param_init is None and not any(
            pattern in new_param_name for pattern in LEGACY_ALLOWED_NEW_PARAM_PATTERNS
        ):
            logger.error(
                "Unsupported new parameter: %s. Allowed legacy patterns: %s",
                new_param_name,
                LEGACY_ALLOWED_NEW_PARAM_PATTERNS,
            )
            raise ValueError(
                f"New parameter '{new_param_name}' is not supported. "
                "Checkpoint-specific synthesized parameters should either match "
                f"{LEGACY_ALLOWED_NEW_PARAM_PATTERNS} or declare missing_param_init."
            )
        if missing_param_init == "ones" or any(
            p in new_param_name
            for p in (
                "wcscales",
                "wtscale",
                "input_scale",
                "weight_scale",
                "norm_q",
                "norm_k",
            )
        ):
            init_like = torch.ones_like
        elif missing_param_init == "zeros" or missing_param_init is None:
            init_like = torch.zeros_like
        else:
            raise ValueError(
                f"Unsupported missing_param_init={missing_param_init!r} for {new_param_name}"
            )
        if not hasattr(meta_sharded_param, "device_mesh"):
            sharded_tensor = init_like(
                meta_sharded_param, device=device, dtype=meta_sharded_param_dtype
            )
            if cpu_offload and not is_fsdp_model:
                sharded_tensor = sharded_tensor.cpu()
        else:
            full_tensor = init_like(
                meta_sharded_param, device=device, dtype=meta_sharded_param_dtype
            )
            sharded_tensor = _distribute_no_collective(
                full_tensor, meta_sharded_param
            )
            if cpu_offload:
                sharded_tensor = sharded_tensor.cpu()
        sharded_sd[new_param_name] = nn.Parameter(sharded_tensor)
    # choose `assign=True` since we cannot call `copy_` on meta tensor


    return model.load_state_dict(sharded_sd, strict=strict, assign=True)


# SGLANG_FSDP_LITE_V1
def _install_fsdp_lite(model, device):
    """FSDP-lite V5: 动态注册表 hook(修参数身份断裂) + 防重入."""
    import torch as _t
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    world = dist.get_world_size()
    # SGLANG_LITE_ENTRY_PROBE_V1
    import os as _os_lep

    if _os_lep.environ.get("SGLANG_MM_IDPROBE") == "1":
        print(
            f"[lite-entry] rank={dist.get_rank()} world={world} model_id={id(model)}",
            flush=True,
        )
    if world <= 1:
        logger.info("fsdp-lite: world=1, nothing to do")
        return

    global _SGL_LITE_DONE
    try:
        _SGL_LITE_DONE
    except NameError:
        _SGL_LITE_DONE = set()
    if id(model) in _SGL_LITE_DONE:
        logger.info("fsdp-lite: model %s already installed, skip", type(model).__name__)
        return
    _SGL_LITE_DONE.add(id(model))

    shard_conditions, _ = _resolve_fsdp_shard_conditions(model, None)
    groups = []
    if hasattr(model, "token_refiner") and hasattr(model.token_refiner, "blocks") and hasattr(model, "blocks"):
        # MiniMax H3 executes token refiners first, then DiT blocks in index order.
        groups = list(model.token_refiner.blocks) + list(model.blocks)
    else:
        for n, m in reversed(list(model.named_modules())):
            if any([sc(n, m) for sc in shard_conditions]):
                groups.append(m)
    logger.info("fsdp-lite: %d hook groups", len(groups))

    materialized = 0
    for m in groups:
        for sub in m.modules():
            for name, p in list(sub.named_parameters(recurse=False)):
                if not p.is_floating_point():
                    continue
                d = p.data
                if not isinstance(d, DTensor):
                    continue
                local = d.to_local().contiguous()
                new_p = torch.nn.Parameter(local, requires_grad=p.requires_grad)
                for k, v in p.__dict__.items():
                    if not k.startswith("_"):
                        setattr(new_p, k, v)
                sub._parameters[name] = new_p
                materialized += 1
    logger.info("fsdp-lite: materialized %d DTensor params", materialized)

    byte_need = 0
    group_slots = []
    for m in groups:
        ps = []
        seen = set()
        for _pn, p in m.named_parameters(recurse=True):
            if p.is_floating_point() and id(p) not in seen:
                seen.add(id(p))
                ps.append(p)
        if not ps:
            group_slots.append(None)
            continue
        shards = [p.data.reshape(-1).contiguous() for p in ps]
        slab = _t.cat(shards, 0) if len(shards) > 1 else shards[0].clone()
        need = slab.numel() * world * slab.element_size()
        byte_need = max(byte_need, need)
        group_slots.append((m, ps, shards, slab))
    _prefetch = _os_lep.environ.get("SGLANG_MM_FSDP_PREFETCH") == "1"
    _pool_count = 2 if _prefetch else 1
    lite_pools = [
        _t.empty(byte_need, dtype=_t.uint8, device=device) for _ in range(_pool_count)
    ]
    logger.info(
        "fsdp-lite: pool %.2f GB x %d, %d groups",
        byte_need / 1024**3, _pool_count, len(groups),
    )
    _prefetch_entries = {}
    _prefetch_events = [None] * len(groups)
    _prefetch_pending = [False] * len(groups)
    _prefetch_stream = _t.cuda.Stream(device=device) if _prefetch else None

    def _issue_prefetch(index, current_stream):
        if _prefetch_pending[index]:
            return
        full, shard = _prefetch_entries[index]
        # Do not overwrite the other pool until the compute stream has passed
        # the layer that last used it.
        _prefetch_stream.wait_stream(current_stream)
        with _t.cuda.stream(_prefetch_stream):
            dist.all_gather_into_tensor(full, shard)
        event = _t.cuda.Event()
        event.record(_prefetch_stream)
        _prefetch_events[index] = event
        _prefetch_pending[index] = True

    first_log = [True]

    for _gi, g in enumerate(group_slots):
        if not g:
            continue
        m, ps, shards, slab = g
        nb = slab.numel() * world * slab.element_size()
        slab_full = lite_pools[_gi % _pool_count][:nb].view(slab.dtype).view(-1)
        slab2 = slab_full.view(world, -1)
        _prefetch_entries[_gi] = (slab_full, slab)

        # meta: (属主模块, 参数名, 偏移, 分片长, 全量形状, 原分片) —— 不存 Parameter 引用!
        param_owner = {}
        for sub in m.modules():
            for name, p in sub.named_parameters(recurse=False):
                if p.is_floating_point():
                    param_owner[id(p)] = (sub, name)
        meta = []
        off = 0
        for p, sh in zip(ps, shards):
            se = sh.numel()
            full_shape = (p.data.shape[0] * world,) + tuple(p.data.shape[1:])
            owner = param_owner.get(id(p))
            if owner is None:
                logger.warning("fsdp-lite: param owner missing, skip dynamic bind")
                meta.append((None, None, off, se, full_shape, sh))
            else:
                meta.append((owner[0], owner[1], off, se, full_shape, sh))
            off += se
        assert off == slab.numel()

        def _mk_pre(slab_full=slab_full, slab2=slab2, slab=slab, meta=meta, _gi=_gi):
            def _pre(_module, _args):
                # SGLANG_REFPROBE_MARK_V1
                _module._sgl_pre_fired = getattr(_module, "_sgl_pre_fired", 0) + 1
                # SGLANG_GATHER_TIME_V1
                import os as _os_gt

                if _os_gt.environ.get("SGLANG_MM_GATHER_TIME") == "1":
                    import time as _time_gt

                    _gst = getattr(_mk_pre, "_gst", None)
                    if _gst is None:
                        _gst = {"n": 0, "total": 0.0}
                        _mk_pre._gst = _gst
                    _gt0 = _time_gt.perf_counter()
                if _prefetch:
                    _cur_lite = _t.cuda.current_stream()
                    if not _prefetch_pending[_gi]:
                        _issue_prefetch(_gi, _cur_lite)
                    _cur_lite.wait_event(_prefetch_events[_gi])
                    _prefetch_pending[_gi] = False
                else:
                    dist.all_gather_into_tensor(slab_full, slab)
                if _os_gt.environ.get("SGLANG_MM_GATHER_TIME") == "1":
                    _gst["n"] += 1
                    _gst["total"] += _time_gt.perf_counter() - _gt0
                    if _gst["n"] % 52 == 0 and dist.get_rank() == 0:
                        print(
                            f"[gather-time] n={_gst['n']} step_avg_ms={_gst['total'] / 52 * 1000:.2f} "
                            f"per_gather_ms={_gst['total'] / _gst['n'] * 1000:.2f}",
                            flush=True,
                        )
                # SGLANG_SLABTRACE_V1
                import os as _os_st
                if _os_st.environ.get("SGLANG_MM_SLABTRACE") == "1":
                    _st_ctr = getattr(_pre, "_st_ctr", 0) + 1
                    _pre._st_ctr = _st_ctr
                    if _st_ctr <= 3 or _st_ctr % 48 == 1:
                        print(
                            f"[slab-trace] g{_gi} ctr{_st_ctr} slab_std={float(slab.float().std()):.4f} "
                            f"slab_ptr={slab.data_ptr()} pool_dst_ptr={slab_full.data_ptr()}",
                            flush=True,
                        )
                if first_log[0] and _gi == 0 and dist.get_rank() == 0:
                    first_log[0] = False
                    sub0, name0, o0, se0, fs0, _sh0 = meta[0]
                    if sub0 is not None:
                        cur = sub0._parameters.get(name0)
                        logger.info(
                            "fsdp-lite V5 first-bind: mod_id=%s reg_id=%s reg_ptr=%s pool_ptr=%s same=%s",
                            id(sub0), id(cur), cur.data_ptr() if cur is not None else None,
                            slab_full[o0:o0 + se0].data_ptr(),
                            (cur is not None) and (cur.data_ptr() == slab_full[o0:o0 + se0].data_ptr()),
                        )
                for sub, name, o, se, full_shape, _sh in meta:
                    if sub is None:
                        continue
                    view = slab2[:, o:o + se].reshape(-1).view(full_shape)
                    # SGLANG_PTRCORR_V1-pre
                    import os as _os_pc
                    if _os_pc.environ.get("SGLANG_MM_SLABTRACE") == "1":
                        _pc = getattr(_pre, "_pc", 0) + 1
                        _pre._pc = _pc
                        if _pc <= 80 and se > 10000000:
                            print(f"[ptrcorr-pre] g{_gi} sub={id(sub)} name={name} set_view_ptr={view.data_ptr()}", flush=True)
                    # SGLANG_SHADOW_FIX_V1: 属性路径检查 + 影子清除
                    cur = getattr(sub, name, None)
                    if isinstance(cur, torch.nn.Parameter):
                        cur.data = view
                    else:
                        sub._parameters[name] = torch.nn.Parameter(view, requires_grad=False)
                        sub.__dict__.pop(name, None)
                if _prefetch:
                    _next_lite = _gi + 1
                    while _next_lite < len(group_slots) and group_slots[_next_lite] is None:
                        _next_lite += 1
                    if _next_lite < len(group_slots):
                        _issue_prefetch(_next_lite, _cur_lite)
            return _pre

        def _mk_post(meta=meta):
            def _post(_module, _args, _output):
                for sub, name, _o, _se, _fs, sh in meta:
                    if sub is None:
                        continue
                    cur = getattr(sub, name, None)
                    if isinstance(cur, torch.nn.Parameter):
                        cur.data = sh
            return _post

        m.register_forward_pre_hook(_mk_pre())
        m.register_forward_hook(_mk_post())
        logger.info(
            "fsdp-lite V5 owners g%d: %s",
            _gi, [id(s) for s, _n, _o, _se, _fs, _sh in meta if s is not None],
        )
    logger.info("fsdp-lite hooks installed (V5 dynamic-registry)")
    # SGLANG_LITE_INSTALLED_PROBE_V1
    import os as _os_lip

    if _os_lip.environ.get("SGLANG_MM_IDPROBE") == "1":
        print(
            f"[lite-installed] rank={dist.get_rank()} model_id={id(model)} "
            f"groups={len(groups)} materialized={materialized}",
            flush=True,
        )

    # SGLANG_PREWARM_ALLOC_V1
    import os as _os_pw
    if _os_pw.environ.get("SGLANG_MM_PREWARM_ALLOC") == "1":
        try:
            _pw_shapes = [
                (4720, 5376), (9440, 5376),
                (4720, 21504), (9440, 21504),
                (4720, 28672), (9440, 28672),
                (4720, 56, 128), (9440, 56, 128),
                (4720, 56, 64), (9440, 56, 64),
                (1, 5376), (1, 21504), (1, 28672),
            ]
            _pw_keep = []
            for _s in _pw_shapes:
                _pw_keep.append(_t.empty(_s, dtype=_t.bfloat16, device=device))
                _pw_keep.append(_t.empty(_s, dtype=_t.float32, device=device))
            for _mb in (8, 33, 66, 128, 256, 512):
                _pw_keep.append(_t.empty(_mb * 1024 * 1024, dtype=_t.uint8, device=device))
            _t.cuda.synchronize()
            del _pw_keep
            logger.info("fsdp-lite: alloc prewarm done (%d blocks)", len(_pw_shapes) * 2 + 6)
        except Exception as _e:
            logger.warning("fsdp-lite: prewarm failed: %s", _e)

    # SGLANG_WEIGHT_ORACLE_V1
    import os
    if os.environ.get("SGLANG_MM_WEIGHT_ORACLE") == "1":
        try:
            _weight_oracle(model, world)
        except Exception as _e:
            logger.warning("weight oracle failed: %s", _e)


def _weight_oracle(model, world):
    """gather 重组真实参数 vs safetensors 原值对拍(rank0 比对并打印)."""
    import glob
    import os

    import torch as _t
    import torch.distributed as dist
    from safetensors.torch import load_file

    rank = dist.get_rank()
    targets = [
        "blocks.0.attn.qkv_proj.weight",
        "blocks.0.mlp.fc1.weight",
        "blocks.3.attn.out_proj.weight",
        "blocks.0.adaln_proj.linear.weight",
        "blocks.0.adaln_proj.linear.bias",
        "blocks.0.attn.qkv_proj.bias",
        "blocks.0.attn.out_proj.bias",
        "blocks.0.mlp.fc2.bias",
    ]
    name_map = dict(model.named_parameters())

    ckpt_dir = os.path.join(
        os.environ.get("MODEL_PATH", "/models/MiniMax-H3/FL2VA"),
        "transformer",
    )
    shard_files = sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors")))
    expected = {}
    if rank == 0:
        for f in shard_files:
            sd = load_file(f)
            for k, v in sd.items():
                for tg in targets:
                    if k == tg or k.endswith(tg):
                        expected[tg] = v
                        break
            if len(expected) == len(targets):
                break

    for tg in targets:
        param = None
        for full_name, p in name_map.items():
            if full_name == tg or full_name.endswith(tg):
                param = p
                break
        if param is None:
            if rank == 0:
                logger.warning("weight-oracle: model param not found: %s", tg)
            continue
        d = param.data
        # SGLANG_ORACLE_REPL_V1: 全尺寸(复制)参数 — 所有 rank 一致跳过(防死锁)
        if tg in expected and d.numel() == expected[tg].numel():
            if rank == 0:
                _exp_r = expected[tg].reshape(-1).to(device=d.device, dtype=d.dtype)
                _mx_r = (d.reshape(-1).float() - _exp_r.float()).abs().max().item()
                logger.info(
                    "weight-oracle: %s [REPLICATED] shape=%s dtype=%s max_abs_diff=%.6g %s",
                    tg, tuple(d.shape), d.dtype, _mx_r,
                    "PASS" if _mx_r == 0.0 else "FAIL",
                )
            continue
        shard = d.reshape(-1).contiguous()
        n_full = shard.numel() * world
        buf = _t.empty(n_full, dtype=shard.dtype, device=shard.device)
        dist.all_gather_into_tensor(buf, shard)
        if rank == 0 and tg in expected:
            exp = expected[tg].reshape(-1).to(device=buf.device)
            if tuple(exp.shape) != tuple(buf.shape):
                logger.info(
                    "weight-oracle: %s SHAPE-MISMATCH buf=%s exp=%s dtype=%s",
                    tg, tuple(buf.shape), tuple(exp.shape), param.dtype,
                )
                exp = None
            else:
                exp = exp.to(buf.dtype)
            if exp is not None:
                diff = (buf - exp).abs()
                mx = diff.max().item()
                ok = mx == 0.0
                logger.info(
                    "weight-oracle: %s shape=%s dtype=%s max_abs_diff=%.6g %s",
                    tg, tuple(buf.shape), param.dtype, mx, "PASS" if ok else "FAIL",
                )
        elif rank == 0:
            logger.warning("weight-oracle: ckpt key not found: %s", tg)
    if rank == 0:
        logger.info("weight-oracle: done")


