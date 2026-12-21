# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Python interface for HCU gfx938 MegaMoE (FP8 W8A8).

This module provides:
  - SymmBuffer: symmetric buffer management (HIP IPC or HIP fabric)
  - get_symm_buffer_for_mega_moe: allocate + exchange peer handles
  - transform_fp8_weights_for_mega_moe: channel-wise FP8 quantization + permute
  - fp8_mega_moe: fused MegaMoE launch

The implementation follows the SM90 MegaMoE single-kernel flow, with:
  - V1 GEMM (gemm_channelwise_stage) for MFMA computation
  - V1 silu_and_mul_quant_channelwise for SwiGLU + per-token quantization
  - DeepEP warp_reduce for 64-lane reductions
"""

import math
import os
import weakref
import torch
import torch.distributed as dist
from types import SimpleNamespace
from typing import Optional, Tuple

try:
    import deepgemm.mega._C as _C
    _MEGA_EXT_AVAILABLE = True
except ImportError:
    _C = None
    _MEGA_EXT_AVAILABLE = False


# W4A8 BM64 shares one compiled kernel across runtime grid/dispatch counts.
# The host defaults to 3 x device CU and checks scratch capacity and residency.
_MEGA_SUPPORTED_ARCHS = ("gfx938", "gfx936")


def _mega_arch_supported(supported_archs=_MEGA_SUPPORTED_ARCHS) -> bool:
    if not _is_hip_backend() or not torch.cuda.is_available():
        return False
    arch = getattr(
        torch.cuda.get_device_properties(torch.cuda.current_device()),
        "gcnArchName", "") or ""
    return arch.split(":")[0].strip() in supported_archs


def _require_mega_support(mode: str) -> None:
    archs = ("gfx938",) if mode == "wfp4a8" else _MEGA_SUPPORTED_ARCHS
    if not _MEGA_EXT_AVAILABLE or not _mega_arch_supported(archs):
        raise RuntimeError(
            f"deepgemm.mega (MegaMoE) mode={mode!r} is not supported on this platform. "
            f"The fused kernels for this mode require HCU {' / '.join(archs)}."
        )


# DG_MEGA_CFG_ALLGATHER=1: before each fused launch, all-gather the actual
# per-rank token counts so the kernel's per-expert density heuristic uses
# the true cross-rank total instead of the capacity upper bound.  Costs
# ~0.25-0.3 ms per call; opt-in, off by default.
_MEGA_CFG_ALLGATHER = os.environ.get("DG_MEGA_CFG_ALLGATHER", "0") == "1"


def _gather_tokens_all_ranks(sym_buffer: "SymmBuffer", num_tokens: int) -> int:
    """All-gather actual token counts across ranks; returns the global sum."""
    local = torch.tensor([num_tokens], dtype=torch.int64, device="cuda")
    out = torch.zeros(sym_buffer.group.size(), dtype=torch.int64,
                      device=local.device)
    dist.all_gather_into_tensor(out, local, group=sym_buffer.group)
    return int(out.sum().item())


def _is_hip_backend() -> bool:
    return torch.version.hip is not None


def _align(x: int, alignment: int) -> int:
    return (x + alignment - 1) // alignment * alignment


# ---------------------------------------------------------------------------
# Peer-memory transport for the symmetric buffers.
#
# HIP IPC handles only reach GPUs of the same node. On an HCU supernode the
# ranks are spread over several hosts, so the buffers must instead be exported
# through DTK HIP fabric handles (hipHsaExtRpcMemoryCreate / AttachDevice).
# Transport is an explicit, orthogonal choice: the EP/rank count never
# switches the mode, so existing single-node runs keep the exact IPC path.
# ---------------------------------------------------------------------------
_PEER_MEMORY_IPC = "ipc"
_PEER_MEMORY_FABRIC = "fabric"
_PEER_MEMORY_ENV = "DG_MEGA_PEER_MEMORY"
# Accept the HCU-named alias used by supernode launch scripts.
_PEER_MEMORY_ENV_COMPAT = "MEGAMOE_HCU_PEER_MEMORY"


def _peer_memory_mode(override: Optional[str] = None) -> str:
    value = override
    if value is None:
        value = os.environ.get(_PEER_MEMORY_ENV) or os.environ.get(_PEER_MEMORY_ENV_COMPAT)
    if value is None or value.strip().lower() in ("", "0", "false", "off", "no", "ipc"):
        return _PEER_MEMORY_IPC
    if value.strip().lower() in ("1", "true", "on", "yes", "rpc", "fabric", "mnvl"):
        return _PEER_MEMORY_FABRIC
    raise ValueError(
        f"{_PEER_MEMORY_ENV} must be unset/ipc or one of "
        "rpc/fabric/mnvl/1/true/on/yes"
    )


def _require_fabric_support() -> None:
    """Fail loudly if the installed extension predates HIP fabric support."""
    if not hasattr(_C, "allocate_hip_fabric_buffer"):
        raise RuntimeError(
            f"{_PEER_MEMORY_ENV}=rpc requires a MegaMoE extension with HIP "
            "fabric peer-memory support. Rebuild and reinstall the wheel; "
            "the installed _C extension has no fabric buffer bindings."
        )


# ---------------------------------------------------------------------------
# Decode (phased) backend selection.
#
# The public API (SymmBuffer / get_symm_buffer_for_mega_moe /
# transform_weights_for_mega_moe / fp8_mega_moe) is unchanged: nobody passes a
# backend flag.  Everything is decided from the environment plus the model
# shape, and the buffer, the weight packing and the C++ launcher all read the
# SAME predicate so they can never disagree.
#
#   MEGAMOE_W8A8_DECODE_OPT_ENABLE=1    force the decode phased kernel where compiled
#                              (also selects the pair32 weight pack)
#   MEGAMOE_W8A8_DECODE_OPT_ENABLE=0    force the original unified LL/HT flow (w6 pack)
#   MEGAMOE_W8A8_DECODE_OPT_ENABLE unset
#                              auto: enable when num_max_tokens_per_rank is
#                              <= MEGAMOE_W8A8_DECODE_OPT_THRESHOLD (default 256),
#                              then apply the usual shape/topology checks
#   MEGAMOE_W8A8_DECODE_OPT_THRESHOLD
#                              auto-enable capacity threshold (default 256)
#   DG_MEGA_DECODE_MAX_CAP     advisory warning bound (default 256).  Larger
#                              capacities only print a warning -- they do NOT
#                              silently switch backends, because the weights
#                              were already packed for the selected one.
#   DG_MEGA_DECODE_VARIANT     "phased" reproduces the Step5 baseline schedule
#   MEGAMOE_W8A8_DECODE_INTERLEAVE=1
#                              interleave fixed-placement FP8 weights at load time.
#                              Requires fixed expert placement.
#   MEGAMOE_W8A8_DECODE_COMPACT_CARRIER=1
#                              store compact FP8 payloads in shape-preserving
#                              pair32 tensors for fixed-placement inference.
# ---------------------------------------------------------------------------
# Compiled decode shapes: (num_topk, hidden, intermediate_hidden).  Exact
# (experts_per_rank, num_ranks) topologies use specialized decode kernels;
# every other compatible topology takes the generic <0,0> decode instance with
# runtime topology.  This mirrors LAUNCH_MEGA_MOE_DECODE in mega_moe.cu.
_DECODE_PHASED_SHAPES = frozenset({
    (8, 4096, 1536),   # step5 decode
    (6, 5120, 2304),   # V4.1 topk6 decode
    (3, 5120, 2304),   # dspark-mark topk3 decode
})
# Keep in sync with kMaxExpertsPerRank in csrc/megamoe/kernels/params.h.
# The decode kernel folds up to ceil(experts_per_rank / 64) experts per lane.
_DECODE_MAX_EXPERTS_PER_RANK = 256
_DECODE_PHASED_DEFAULT_THRESHOLD = 256
_DECODE_PHASED_DEFAULT_MAX_CAP = 256
_DECODE_PHASED_WARNED = set()
_DECODE_INTERLEAVE = os.getenv("MEGAMOE_W8A8_DECODE_INTERLEAVE") == "1"
_DECODE_GROUPED = os.getenv("MEGAMOE_W8A8_DECODE_GROUPED", "1") != "0"
_DECODE_COMPACT_CARRIER = os.getenv("MEGAMOE_W8A8_DECODE_COMPACT_CARRIER") == "1"
# Capacity hint for APIs that run before a SymmBuffer exists (notably the
# weight packer).  SymmBuffer also refreshes it, so late callers stay in sync.
_DECODE_PHASED_MAX_TOKENS_HINT: Optional[int] = None


def set_megamoe_w8a8_decode_opt_max_tokens(num_max_tokens_per_rank: Optional[int]) -> None:
    """Record the per-rank capacity for the env-unset auto-enable decision.

    This does not change any kernel/weight decision by itself; it only gives
    ``transform_weights_for_mega_moe`` (which has no capacity argument) the
    same number that the SymmBuffer/launcher will use.
    """
    global _DECODE_PHASED_MAX_TOKENS_HINT
    _DECODE_PHASED_MAX_TOKENS_HINT = (
        None if num_max_tokens_per_rank is None
        else max(0, int(num_max_tokens_per_rank))
    )


def decode_phased_threshold() -> int:
    """Capacity at/below which an unset MEGAMOE_W8A8_DECODE_OPT_ENABLE auto-enables."""
    try:
        threshold = int(os.environ.get(
            "MEGAMOE_W8A8_DECODE_OPT_THRESHOLD",
            str(_DECODE_PHASED_DEFAULT_THRESHOLD),
        ))
    except ValueError:
        return _DECODE_PHASED_DEFAULT_THRESHOLD
    return max(0, threshold)


def decode_phased_build_enabled(
    num_max_tokens_per_rank: Optional[int] = None,
) -> bool:
    """Resolve the decode backend's initial ON/OFF state.

    - ``MEGAMOE_W8A8_DECODE_OPT_ENABLE=1`` -> ON regardless of capacity.
    - ``MEGAMOE_W8A8_DECODE_OPT_ENABLE=0`` -> OFF regardless of capacity.
    - unset/empty -> ON when ``num_max_tokens_per_rank`` is at/below the
      threshold (default 256), otherwise OFF.

    ``num_max_tokens_per_rank=None`` uses the process-wide hint recorded by
    ``set_megamoe_w8a8_decode_opt_max_tokens`` / ``SymmBuffer``.  If no hint has been set
    yet (for example weight packing happens before model runtime setup), the
    documented default capacity 256 is used.
    """
    if not _C.get_mega_moe_hip_build_config().get("decode_phased", True):
        return False
    value = os.environ.get("MEGAMOE_W8A8_DECODE_OPT_ENABLE")
    if value is not None and value.strip() != "":
        return value.strip() == "1"
    if num_max_tokens_per_rank is None:
        num_max_tokens_per_rank = _DECODE_PHASED_MAX_TOKENS_HINT
    if num_max_tokens_per_rank is None:
        num_max_tokens_per_rank = _DECODE_PHASED_DEFAULT_THRESHOLD
    return int(num_max_tokens_per_rank) <= decode_phased_threshold()


def decode_phased_max_cap() -> int:
    try:
        return int(os.environ.get(
            "DG_MEGA_DECODE_MAX_CAP", str(_DECODE_PHASED_DEFAULT_MAX_CAP)))
    except ValueError:
        return _DECODE_PHASED_DEFAULT_MAX_CAP


def decode_enabled_for_config(
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_ranks: int,
) -> bool:
    """Single source of truth for "does this config use the decode backend?".

    Mirrors the runtime predicate in mega_moe.cu (`use_decode_phased`); keep
    both in sync.  The initial ON/OFF state comes from the env/capacity
    threshold, then the shape/topology checks below decide whether a compiled
    decode instance is actually available.
    """
    if not decode_phased_build_enabled(num_max_tokens_per_rank):
        return False
    if num_ranks <= 0 or num_experts % num_ranks != 0:
        return False
    experts_per_rank = num_experts // num_ranks
    # Ranks stay within one 64-lane warp.  Experts may exceed 64: the kernel
    # folds ceil(experts_per_rank/64) experts per lane, up to kMaxExpertsPerRank.
    if not (0 < num_ranks <= 64 and
            0 < experts_per_rank <= _DECODE_MAX_EXPERTS_PER_RANK):
        return False
    key = (int(num_topk), int(hidden), int(intermediate_hidden))
    return key in _DECODE_PHASED_SHAPES


def _warn_decode_capacity(num_max_tokens_per_rank: int) -> None:
    """Warn once when the capacity is above the advisory decode bound."""
    max_cap = decode_phased_max_cap()
    if num_max_tokens_per_rank <= max_cap:
        return
    key = int(num_max_tokens_per_rank)
    if key in _DECODE_PHASED_WARNED:
        return
    _DECODE_PHASED_WARNED.add(key)
    print(
        f"[megamoe][WARNING] MEGAMOE_W8A8_DECODE_OPT_ENABLE is enabled but "
        f"num_max_tokens_per_rank={num_max_tokens_per_rank} exceeds "
        f"DG_MEGA_DECODE_MAX_CAP={max_cap}: the decode phased kernel is tuned "
        f"for small token counts, so throughput may be lower than the unified "
        f"path at this capacity (set MEGAMOE_W8A8_DECODE_OPT_ENABLE=0 to use the "
        f"unified LL/HT flow, lower MEGAMOE_W8A8_DECODE_OPT_THRESHOLD, or raise "
        f"DG_MEGA_DECODE_MAX_CAP to silence this warning).",
        flush=True,
    )


def _weight_shape_is_decode_capable(l1_weights, l2_weights) -> bool:
    """Shape-only verdict for the weight packer (it cannot see topk/ranks/cap).

    Derives (experts_per_rank, hidden, intermediate_hidden) from the weight
    tensors and checks the decode shape family.  Any topology in the family is
    acceptable because the launcher falls back to the generic <0,0> decode
    kernel when it does not match a specialized <experts_per_rank, ranks>.
    """
    if l1_weights.dim() < 3 or l2_weights.dim() < 3:
        return False
    experts_per_rank = int(l1_weights.size(0))
    if experts_per_rank <= 0 or experts_per_rank > _DECODE_MAX_EXPERTS_PER_RANK:
        return False
    hidden = int(l1_weights.numel()) // experts_per_rank // (2 * int(l2_weights.size(-1)))
    intermediate_hidden = int(l2_weights.size(-1))
    return (hidden, intermediate_hidden) in {
        (h, ih) for (_topk, h, ih) in _DECODE_PHASED_SHAPES
    }


# ---------------------------------------------------------------------------
# W4A8 MLS (gfx938 zero-grid-sync U1_OFFSET_BIN prefill + decode) selection.
#
# Controlled by DG_W4A8_MLS ("1" = force ON, "0" = force OFF, unset = auto).
# In auto mode on gfx938, MLS is enabled for ALL supported shapes (Prefill AND
# Decode, with unified single 5D weight layout and CUDA Graph support) unless
# legacy overrides (DG_W4A8_MLS=0, W4A8_BM=16/32, W4A8_L1_LAYOUT=plain, or an
# explicit DG_W4A8_MLS_THRESHOLD >= hint) are set.
# Both transform_weights_for_mega_moe and SymmBuffer consult this exact same
# predicate so weight packing and buffer allocation never disagree.
# ---------------------------------------------------------------------------
_W4A8_MLS_DEFAULT_THRESHOLD = 0
_W4A8_MLS_MAX_TOKENS_HINT: Optional[int] = None


def set_megamoe_w4a8_mls_max_tokens(num_max_tokens_per_rank: Optional[int]) -> None:
    """Record per-rank capacity hint for W4A8 MLS vs legacy decode selection."""
    global _W4A8_MLS_MAX_TOKENS_HINT
    _W4A8_MLS_MAX_TOKENS_HINT = (
        None if num_max_tokens_per_rank is None
        else max(0, int(num_max_tokens_per_rank))
    )


def w4a8_mls_build_enabled(tile256: bool = True) -> bool:
    if not tile256 or not _MEGA_EXT_AVAILABLE or not hasattr(_C, "w4a8_mls_launch"):
        return False
    if not _mega_arch_supported(("gfx938",)):
        return False
    env = os.environ.get("DG_W4A8_MLS")
    if env is not None and env.strip() != "":
        if env.strip() not in ("0", "1"):
            raise ValueError(f"DG_W4A8_MLS must be 0 or 1, got {env!r}")
        return env.strip() == "1"
    if os.environ.get("W4A8_BM", "").strip() in ("16", "32"):
        return False
    if os.environ.get("W4A8_L1_LAYOUT", "").strip() == "plain":
        return False
    if _W4A8_MLS_MAX_TOKENS_HINT is not None:
        try:
            thr = int(os.environ.get("DG_W4A8_MLS_THRESHOLD", str(_W4A8_MLS_DEFAULT_THRESHOLD)))
        except ValueError:
            thr = _W4A8_MLS_DEFAULT_THRESHOLD
        if _W4A8_MLS_MAX_TOKENS_HINT <= thr:
            return False
    return True


def w4a8_mls_enabled_for_config(
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_ranks: int,
) -> bool:
    if not w4a8_mls_build_enabled(tile256=True):
        return False
    h = int(hidden)
    ih = int(intermediate_hidden)
    topk = int(num_topk)
    if not (h >= 256 and h % 256 == 0 and ih >= 256 and ih % 256 == 0):
        return False
    if not (1 <= topk <= 32):
        return False
    if not (1 <= num_ranks <= 32 and num_experts > 0 and num_experts % num_ranks == 0):
        return False
    epr = num_experts // num_ranks
    if not (1 <= epr <= 128 and num_experts <= 1024):
        return False
    if not (1 <= num_max_tokens_per_rank <= 131072):
        return False
    return True


def _w4a8_hang_fix_shape_supported(
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_ranks: int,
) -> bool:
    shape = (int(hidden), int(intermediate_hidden), int(num_topk))
    v41 = shape == (5120, 2304, 6) and (
        (num_ranks == 4 and num_experts == num_ranks * 48)
        or (num_ranks == 8 and num_experts in (num_ranks * 48, num_ranks * 52, num_ranks * 56))
        or (num_ranks == 16 and num_experts == 384)
    )
    v42 = (
        shape == (6144, 2048, 8)
        and num_ranks == 16
        and num_experts in (num_ranks * 16, num_ranks * 17)
    )
    return v41 or v42


def _w4a8_hang_fix_env_compatible(
    num_experts: int,
    hidden: int,
    intermediate_hidden: int,
    num_ranks: int,
) -> bool:
    """Return True when current W4A8_* env overrides are compatible with W4A8HangFix."""
    def _env_int(name: str, default: int) -> Optional[int]:
        raw = os.environ.get(name)
        if raw is None or raw.strip() == "":
            return default
        try:
            return int(raw.strip())
        except ValueError:
            return None

    if _env_int("W4A8_BM", 64) != 64:
        return False
    layout = os.environ.get("W4A8_L1_LAYOUT", "").strip()
    if layout and layout != "tile256":
        return False
    if _env_int("W4A8_NDISP", 48) != 48:
        return False
    if _env_int("W4A8_LOCAL_CONTROL_CACHED", 1) != 1:
        return False
    if _env_int("W4A8_BLOCK_TIMER", 0) != 0:
        return False
    if _env_int("W4A8_SPIN_TRAP", 0) != 0:
        return False
    if _env_int("W4A8_L2_PREEMPT_TAIL", 48) != 48:
        return False
    grid = _env_int("W4A8_GRID", 240)
    if grid is None or not (49 <= grid <= 240):
        return False

    v42 = (int(hidden), int(intermediate_hidden)) == (6144, 2048)
    raw_ng = os.environ.get("W4A8_L1_NGROUP", "").strip()
    if raw_ng:
        ng = _env_int("W4A8_L1_NGROUP", 0)
        if v42:
            if ng not in (1, 2, 4):
                return False
        else:
            if ng != 3:
                return False

    raw_pe = os.environ.get("W4A8_L1_PREPULL_EXPERTS", "").strip()
    raw_pp = os.environ.get("W4A8_L1_PULL_SMS", "").strip()
    if raw_pe or raw_pp:
        epr = num_experts // num_ranks
        pe = _env_int("W4A8_L1_PREPULL_EXPERTS", 2 if v42 else 8)
        pp = _env_int("W4A8_L1_PULL_SMS", 16)
        if pe is None or pp is None:
            return False
        if not ((pe == 0 and pp == 0) or (1 <= pe <= epr and 1 <= pp < 48)):
            return False
    return True


def w4a8_hang_fix_enabled_for_config(
    num_experts: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_ranks: int,
) -> bool:
    """Return True when the legacy W4A8 path should use the hang-fix scheduler.

    Default behavior (W4A8_HANG_FIX unset): enabled automatically for all
    configs and env overrides supported by W4A8HangFix (e.g. gfx936 default
    and gfx938 with DG_W4A8_MLS=0). Set W4A8_HANG_FIX=0 to explicitly opt out
    (e.g. for CUDA Graph capture), or W4A8_HANG_FIX=1 to force it strictly.
    """
    raw = os.environ.get("W4A8_HANG_FIX")
    if raw is not None and raw.strip() != "":
        val = raw.strip()
        if val not in ("0", "1"):
            raise ValueError("W4A8_HANG_FIX must be 0 or 1")
        return val == "1"
    if not _MEGA_EXT_AVAILABLE or not hasattr(_C, "w4a8_mega_moe_hang_fix"):
        return False
    if not _w4a8_hang_fix_shape_supported(
        num_experts, num_topk, hidden, intermediate_hidden, num_ranks
    ):
        return False
    return _w4a8_hang_fix_env_compatible(
        num_experts, hidden, intermediate_hidden, num_ranks
    )


class SymmBuffer:
    """Symmetric buffer for MegaMoE (HIP IPC or HIP fabric peer memory).

    Allocates a shared buffer across ranks, exchanges handles via
    dist.all_gather_object, and installs peer pointers. The buffer layout
    follows SM90 SM90Workspace + buffer slices (with per-token SF).

    HIP IPC is the default; DG_MEGA_PEER_MEMORY=rpc selects HIP fabric
    handles for supernode runs. Both transports use uncached device memory.

    W4A8_HANG_FIX defaults to enabled (auto) on all supported BM64 configs
    (including gfx936 and gfx938 when DG_W4A8_MLS=0): H5120/IH2304/topk6
    EP4 (48), EP8 (48, 52, or 56), or EP16 (24 experts/rank), and
    H6144/IH2048/topk8 EP16 (16 or 17 experts/rank). It uses two complete
    workspaces and eager execution on one stream; graph capture is unsupported.
    Set W4A8_HANG_FIX=0 on all ranks before construction to opt out (e.g. for
    CUDA Graph capture), or W4A8_HANG_FIX=1 to require it strictly. On gfx938,
    W4A8 MLS is enabled by default and is already a zero-grid-sync hang-fix path.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        use_fp8_dispatch: bool = True,
        activation: str = "swiglu",
        cuda_graph_max_tokens_per_rank: Optional[int] = None,
        peer_memory_mode: Optional[str] = None,
        mode: str = "w8a8",
        _w4a8_hang_fix_slot: bool = False,
    ):
        self._w4a8_hang_fix = None
        self._w4a8_mls = None
        _require_mega_support(mode)
        if not _is_hip_backend():
            raise RuntimeError("deepgemm.mega is the HIP/HCU MegaMoE package")
        peer_memory_mode = _peer_memory_mode(peer_memory_mode)
        if peer_memory_mode == _PEER_MEMORY_FABRIC:
            _require_fabric_support()
        use_fabric = peer_memory_mode == _PEER_MEMORY_FABRIC
        if mode not in ("w8a8", "w4a8", "wfp4a8"):
            raise ValueError(f"mode must be 'w8a8', 'w4a8', or 'wfp4a8', got {mode!r}")
        use_w4a8_mls = (
            mode == "w4a8"
            and not _w4a8_hang_fix_slot
            and w4a8_mls_enabled_for_config(
                num_experts=num_experts,
                num_max_tokens_per_rank=num_max_tokens_per_rank,
                num_topk=num_topk,
                hidden=hidden,
                intermediate_hidden=intermediate_hidden,
                num_ranks=group.size(),
            )
        )
        if mode in ("w4a8", "wfp4a8"):
            if mode == "wfp4a8":
                get_symm_buffer_size = getattr(_C, "get_symm_buffer_size_for_wfp4a8_mega_moe", None)
                if get_symm_buffer_size is None or not hasattr(_C, "wfp4a8_mega_moe"):
                    raise RuntimeError(
                        "WFP4A8 MegaMoE is not in this build. Rebuild without "
                        "DG_MEGA_BUILD_WFP4A8=0."
                    )
            else:
                get_symm_buffer_size = getattr(_C, "get_symm_buffer_size_for_w4a8_mega_moe", None)
                if not use_w4a8_mls and get_symm_buffer_size is None:
                    raise RuntimeError(
                        "W4A8 MegaMoE is not in this build. Rebuild without "
                        "DG_MEGA_BUILD_W4A8=0."
                    )
            if not use_w4a8_mls:
                supported = (hidden, intermediate_hidden) in ((5120, 2304), (6144, 2048))
                if not supported:
                    raise ValueError(
                        f"{mode.upper()} MegaMoE supports (hidden=5120, intermediate_hidden=2304) "
                        "and (hidden=6144, intermediate_hidden=2048), got "
                        f"{hidden}/{intermediate_hidden}"
                    )

        self.mode = mode
        # Framework-side W4A8/WFP4A8 entry points read ``quant_mode`` on the buffer.
        self.quant_mode = mode if mode in ("w4a8", "wfp4a8") else "fp8"
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        # Keep the weight packer (which has no capacity argument) aligned with
        # this buffer before it makes its own pair32/w6 decision.
        set_megamoe_w8a8_decode_opt_max_tokens(num_max_tokens_per_rank)
        self.cuda_graph_max_tokens_per_rank = int(
            cuda_graph_max_tokens_per_rank
            if cuda_graph_max_tokens_per_rank is not None
            else num_max_tokens_per_rank
        )

        # Decode backend flag: env + capacity threshold (no API parameter).
        # decode=True appends the decode-only fields (route table + BF16 L1
        # activation handoff + single-scale L2 SF) at the tail of the local
        # buffer; decode=False allocates exactly what the unified LL/HT flow
        # needs.  DG_MEGA_DECODE_MAX_CAP is only an advisory warning bound; it
        # does not switch backends after the weights have been packed.
        self.decode = decode_enabled_for_config(
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            num_ranks=group.size(),
        )
        if self.decode:
            _warn_decode_capacity(num_max_tokens_per_rank)

        # On gfx938 with W4A8 MLS enabled, allocate only the compact 2-slot P2P
        # ring + single-buffered local work pool (skipping the legacy 5.5 GB
        # local buffer and dual-workspace duplication).
        if use_w4a8_mls:
            from ._w4a8_mls import W4A8Mls
            self._w4a8_mls = W4A8Mls(self, _C, peer_memory_mode)
            return

        # 1. Compute buffer sizes
        #    ipc_bytes: uncached for P2P regions
        #    local_bytes: regular hipMalloc (with L2 cache) for GEMM staging
        if mode in ("w4a8", "wfp4a8"):
            ipc_bytes, local_bytes, slice_fn = get_symm_buffer_size(
                group.size(),
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
            )
        else:
            ipc_bytes, local_bytes, slice_fn = _C.get_symm_buffer_size_for_mega_moe(
                group.size(),
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
                use_fp8_dispatch,
                activation,
                self.decode,
            )

        print(f"[rank {group.rank()}] SymmBuffer {peer_memory_mode}: "
              f"{ipc_bytes / 1024 / 1024:.2f} MB "
              f"({ipc_bytes} bytes), Local: {local_bytes / 1024 / 1024:.2f} MB "
              f"({local_bytes} bytes), num_ranks={group.size()} num_experts={num_experts} "
              f"num_max_tokens={num_max_tokens_per_rank} num_topk={num_topk} "
              f"hidden={hidden} intermediate_hidden={intermediate_hidden} "
              f"decode={int(self.decode)}", flush=True)

        # 2. Allocate the symmetric buffer. Fabric/RPC handles travel through
        #    the same all_gather_object as IPC handles; only the C++ code that
        #    creates/attaches them differs.
        if use_fabric:
            self.buffer, buffer_ptr, local_handle = (
                _C.allocate_hip_fabric_buffer(ipc_bytes)
            )
            open_handles = _C.open_hip_fabric_handles
        else:
            self.buffer, buffer_ptr, local_handle = _C.allocate_hip_ipc_buffer(ipc_bytes)
            open_handles = _C.open_hip_ipc_handles

        # 2b. Allocate local buffer (regular hipMalloc, with L2 cache — for GEMM)
        self.local_buffer, local_buffer_ptr = _C.allocate_hip_local_buffer(local_bytes)

        # 3. All-gather handles across ALL ranks, including the other nodes
        handles = [None] * group.size()
        dist.all_gather_object(handles, local_handle, group)
        buffer_ptrs = open_handles(handles, group.rank())
        buffer_ptrs[group.rank()] = buffer_ptr

        # 4. Signal buffer for the rank barrier: it must be remote-writable too,
        #    so it follows the same transport as the data buffer.
        #    Need 4 independent barrier slots (dispatch pre-pull, epilogue
        #    pre-combine, post-cleanup, spare) × num_ranks int slots
        signal_num_bytes = _align(max(group.size(), 4) * 4 * 4, 128)
        if use_fabric:
            signal_ptr, signal_handle = (
                _C.allocate_hip_fabric_signal_buffer(signal_num_bytes)
            )
        else:
            signal_ptr, signal_handle = (
                _C.allocate_hip_ipc_signal_buffer(signal_num_bytes)
            )
        signal_handles = [None] * group.size()
        dist.all_gather_object(signal_handles, signal_handle, group)
        signal_ptrs = open_handles(signal_handles, group.rank())
        signal_ptrs[group.rank()] = signal_ptr

        # 5. Install peer pointers
        self.handle = SimpleNamespace(
            buffer_ptrs=buffer_ptrs,
            buffer_ptr=buffer_ptr,
            local_buffer_ptr=local_buffer_ptr,
            signal_ptrs=signal_ptrs,
            signal_buffer_ptr=signal_ptr,
            peer_memory_mode=peer_memory_mode,
        )

        self.buffer.zero_()
        self.local_buffer.zero_()
        _C.set_mega_moe_peer_ptrs(self.buffer, buffer_ptrs, signal_ptrs)
        torch.cuda.synchronize()
        # self.group.barrier()
        dist.barrier(group=self.group)

        # 6. Slice input buffers (from both IPC and local buffers)
        slices = slice_fn(self.buffer, self.local_buffer)
        (
            self.x,
            self.x_sf,
            self.topk_idx,
            self.topk_weights,
            self.l1_acts,
            self.l1_acts_sf,
            self.l2_acts,
            self.l2_acts_sf,
        ) = slices[:8]
        # W4A8 additionally exposes the L1 topk-weight scratch and the two
        # non-P2P staging areas its layout carries (BF16 L1 output for the
        # BM<64 split path, and the per-token L2 output anchor).
        if mode in ("w4a8", "wfp4a8"):
            (self.l1_topk_weights,
             self.l1_output,
             self.l2_output) = slices[8:11]
        else:
            self.l1_topk_weights = None
            self.l1_output = None
            self.l2_output = None

        # Capture the hang-fix scheduler selection once per buffer; never switch
        # workspace lifetime in the middle of a run. Default is enabled (auto)
        # for all supported configs (set W4A8_HANG_FIX=0 to disable). Internal
        # slots use the unchanged allocator.
        if mode == "w4a8" and not _w4a8_hang_fix_slot:
            if w4a8_hang_fix_enabled_for_config(
                num_experts=num_experts,
                num_topk=num_topk,
                hidden=hidden,
                intermediate_hidden=intermediate_hidden,
                num_ranks=group.size(),
            ):
                from ._w4a8_hang_fix import W4A8HangFix
                self._w4a8_hang_fix = W4A8HangFix(self, _C)

    def destroy(self):
        mls = getattr(self, "_w4a8_mls", None)
        if mls is not None:
            mls.destroy()
            self._w4a8_mls = None
            self.handle = None
            self.buffer = None
            self.local_buffer = None
            self.group = None
            return
        hang_fix = getattr(self, "_w4a8_hang_fix", None)
        if hang_fix is not None:
            hang_fix.destroy()
            self._w4a8_hang_fix = None
        if self.handle is not None:
            torch.cuda.synchronize()
            close_handles = (
                _C.close_hip_fabric_handles
                if getattr(self.handle, "peer_memory_mode", _PEER_MEMORY_IPC)
                == _PEER_MEMORY_FABRIC
                else _C.close_hip_ipc_handles
            )
            remote_ptrs = [
                ptr if rank != self.group.rank() else 0
                for rank, ptr in enumerate(self.handle.buffer_ptrs)
            ]
            remote_signal_ptrs = [
                ptr if rank != self.group.rank() else 0
                for rank, ptr in enumerate(self.handle.signal_ptrs)
            ]
            close_handles(remote_ptrs)
            close_handles(remote_signal_ptrs)
            # Both transports allocate the local buffer with
            # hipExtMallocWithFlags and wrap it with torch::from_blob, so the
            # tensor does NOT own the memory: free it explicitly with hipFree.
            _C.free_hip_ipc_buffer(self.handle.buffer_ptr)
            _C.free_hip_ipc_signal_buffer(self.handle.signal_buffer_ptr)
            # Free local GEMM buffer (allocated via hipMalloc, with L2 cache)
            _C.free_hip_local_buffer(self.handle.local_buffer_ptr)
        self.handle = None
        self.buffer = None
        self.local_buffer = None
        self.group = None

    def __del__(self):
        try:
            self.destroy()
        except Exception:
            pass


def get_symm_buffer_for_mega_moe(
    group: dist.ProcessGroup,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    use_fp8_dispatch: bool = True,
    activation: str = "swiglu",
    peer_memory_mode: Optional[str] = None,
    quant_mode: Optional[str] = None,
    **kwargs,
) -> SymmBuffer:
    """Allocate a SymmBuffer for MegaMoE.

    peer_memory_mode: None (read DG_MEGA_PEER_MEMORY), "ipc" for same-node
    HIP IPC, or "rpc"/"fabric" for supernode HIP fabric buffers.

    ``quant_mode`` is the framework-facing alias of the native ``mode``
    argument.  W4A8 capacity is rounded up to 64 so the symmetric layout and
    the pooled-row upper bound stay aligned with the 64-row expert segments.
    """
    if quant_mode is not None:
        if quant_mode not in ("w4a8", "wfp4a8", "fp8", "w8a8"):
            raise ValueError(f"unsupported quant_mode={quant_mode!r}")
        mapped = quant_mode if quant_mode in ("w4a8", "wfp4a8") else "w8a8"
        if "mode" in kwargs and kwargs["mode"] != mapped:
            raise ValueError(
                f"quant_mode={quant_mode!r} conflicts with mode={kwargs['mode']!r}"
            )
        kwargs["mode"] = mapped
    mode = kwargs.get("mode", "w8a8")
    if mode in ("w4a8", "wfp4a8"):
        num_max_tokens_per_rank = ((int(num_max_tokens_per_rank) + 63) // 64) * 64
    return SymmBuffer(
        group,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        use_fp8_dispatch=use_fp8_dispatch,
        activation=activation,
        peer_memory_mode=peer_memory_mode,
        **kwargs,
    )


def transform_fp8_weights_for_mega_moe(
    l1_weights: torch.Tensor,  # [num_experts_per_rank, 2*ih, hidden] BF16
    l2_weights: torch.Tensor,  # [num_experts_per_rank, hidden, ih] BF16
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Channel-wise FP8 quantization for MegaMoE weights.

    Returns:
      l1_w_fp8:  [num_experts_per_rank, 2*ih, hidden] FP8 E4M3 (gate-up interleaved)
      l1_w_sf:   [num_experts_per_rank, 2*ih] FP32 (per-channel scale, interleaved)
      l2_w_fp8:  [num_experts_per_rank, hidden, ih] FP8 E4M3
      l2_w_sf:   [num_experts_per_rank, hidden] FP32 (per-channel scale)
    """
    def quantize_channelwise(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # w: [E, N, K] BF16
        # Per-channel scale: amax over K, one scale per (E, N)
        amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)  # [E, N, 1]
        scale = amax / 448.0  # [E, N, 1]
        w_fp8 = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return w_fp8, scale.squeeze(-1).contiguous()

    # Interleave gate/up in N dimension with granularity 8 before quantization.
    # This enables per-tile SwiGLU in the L1 GEMM epilogue: each BLOCK_N tile
    # contains equal gate/up columns, so SwiGLU can be computed immediately
    # after the L1 GEMM without waiting for all N-blocks.
    l1_weights = interleave_gate_up_weights(l1_weights)

    l1_w_fp8, l1_w_sf = quantize_channelwise(l1_weights)
    l2_w_fp8, l2_w_sf = quantize_channelwise(l2_weights)
    return l1_w_fp8, l1_w_sf, l2_w_fp8, l2_w_sf


def transform_int8_weights_for_mega_moe(
    l1_weights: torch.Tensor,  # [num_experts_per_rank, 2*ih, hidden] BF16
    l2_weights: torch.Tensor,  # [num_experts_per_rank, hidden, ih] BF16
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Channel-wise INT8 quantization for MegaMoE weights (W8A8-INT8).

    Uses symmetric per-channel quantization with scale = amax / 127.0,
    matching DeepEP's _quantize_low_latency_layered quant_type=1 convention.

    Returns:
      l1_w_int8: [num_experts_per_rank, 2*ih, hidden] INT8
      l1_w_sf:   [num_experts_per_rank, 2*ih] FP32 (per-channel scale)
      l2_w_int8: [num_experts_per_rank, hidden, ih] INT8
      l2_w_sf:   [num_experts_per_rank, hidden] FP32 (per-channel scale)
    """
    def quantize_channelwise(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # w: [E, N, K] BF16
        # Per-channel scale: amax over K, one scale per (E, N)
        amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)  # [E, N, 1]
        scale = amax / 127.0  # [E, N, 1]
        w_int8 = torch.round(w / scale).clamp(-127.0, 127.0).to(torch.int8)
        return w_int8, scale.squeeze(-1).contiguous()

    l1_w_int8, l1_w_sf = quantize_channelwise(l1_weights)
    l2_w_int8, l2_w_sf = quantize_channelwise(l2_weights)
    return l1_w_int8, l1_w_sf, l2_w_int8, l2_w_sf


def interleave_gate_up_weights(
    l1_weights: torch.Tensor,  # [E, 2*ih, K]
    *,
    granularity: int = 8,
) -> torch.Tensor:
    """Interleave gate/up rows in the N (output) dimension.

    Input layout (separated halves):
      rows [0, ih)       = gate weights
      rows [ih, 2*ih)    = up weights

    Default output layout (granularity 8):
      rows [0, 8)        = gate[0:8]
      rows [8, 16)       = up[0:8]
      rows [16, 24)      = gate[8:16]
      rows [24, 32)      = up[8:16]
      ...

    This matches NV SM100's granularity-8 interleaving, enabling per-tile
    SwiGLU fusion in the L1 GEMM epilogue.
    """
    E, N, K = l1_weights.shape
    assert N % 2 == 0, f"N must be even, got {N}"
    ih = N // 2
    assert ih % granularity == 0, f"intermediate_hidden must be divisible by {granularity}, got {ih}"
    gate = l1_weights[:, :ih, :].reshape(E, ih // granularity, granularity, K)
    up = l1_weights[:, ih:, :].reshape(E, ih // granularity, granularity, K)
    interleaved = torch.stack([gate, up], dim=2).reshape(E, N, K)
    return interleaved.contiguous()


def interleave_gate_up_scales(
    l1_scales: torch.Tensor,  # [E, 2*ih] FP32
    *,
    granularity: int = 8,
) -> torch.Tensor:
    """Interleave gate/up per-channel scales.

    Must match the weight interleaving from interleave_gate_up_weights.
    """
    return interleave_gate_up_weights(l1_scales.unsqueeze(-1), granularity=granularity).squeeze(-1)


def tile256_gate_up(x: torch.Tensor) -> torch.Tensor:
    """Rearrange separated gate|up into per-tile [gate 256 | up 256].

    Axis 1 of the input is [0, IH) gate and [IH, N) up. Each 512-wide tile of
    the result is gate then the paired up columns. All W4A8 BM paths support
    this layout; L2 down weights do not use it.

    Works for 2D [E, N] (e.g. per-channel scales) and 3D [E, N, K].
    """
    e, n = x.shape[:2]
    if n % 512 != 0:
        raise ValueError(f"N={n} must be a multiple of 512")
    ih = n // 2
    if ih % 256 != 0:
        raise ValueError(f"IH={ih} must be a multiple of 256")
    tiles = n // 512
    tail = x.shape[2:]
    gate = x[:, :ih].reshape(e, tiles, 256, *tail)
    up = x[:, ih:].reshape(e, tiles, 256, *tail)
    return torch.cat([gate, up], dim=2).reshape(e, n, *tail).contiguous()


def _transform_w4a8_weights_for_mega_moe(
    l1_weights,
    l2_weights,
    tile256: bool,
) -> Tuple:
    """W4A8 twin of transform_weights_for_mega_moe.

    Input is the quantized u4 weight ``[E, N, K]`` (int8/uint8, one 4-bit value
    per byte, 0..15) plus its per-channel scale, i.e. the same
    ``(weight, scale)`` contract as the W8A8 entry. Output is the HIPC N32
    packed ``[E, N, K/2]`` int8 tensor the kernel indexes directly.

    ``tile256`` (V4.1 default True) reorders L1 gate/up into per-512-column
    [gate 256 | up 256] tiles and applies the same reorder to the L1 scale.
    BM16/32/64 launches share this layout by default. ``tile256=False`` pairs
    with W4A8_BM=16/32 and W4A8_L1_LAYOUT=plain (or a plain reference kernel).
    L2 never needs the reorder.
    """
    from deepgemm.group_gemm_weight_pack import (
        pack_w4a8_moe_hipc_weight,
        pack_w4a8_weight_k_contiguous,
    )

    l1_sf = l2_sf = None
    if isinstance(l1_weights, tuple):
        l1_weights, l1_sf = l1_weights
    if isinstance(l2_weights, tuple):
        l2_weights, l2_sf = l2_weights

    def _pack(w: torch.Tensor) -> torch.Tensor:
        if w.dtype not in (torch.int8, torch.uint8):
            raise TypeError(
                "W4A8 weights must be quantized u4 as int8/uint8, got "
                f"{w.dtype}. Quantize before calling transform_weights_for_mega_moe."
            )
        if w.dim() != 3:
            raise ValueError(f"W4A8 weight must be [E, N, K], got {tuple(w.shape)}")
        packed_k = pack_w4a8_weight_k_contiguous(w.contiguous())
        # The HIPC N32 shuffle rewrites storage in place.
        return pack_w4a8_moe_hipc_weight(packed_k.clone())

    if tile256:
        if l1_sf is not None:
            l1_sf = tile256_gate_up(l1_sf)
        l1_weights = tile256_gate_up(l1_weights)
    l1_packed = _pack(l1_weights)
    l2_packed = _pack(l2_weights)

    if l1_sf is None and l2_sf is None:
        return l1_packed, l2_packed
    return (l1_packed, l1_sf), (l2_packed, l2_sf)


def transform_weights_for_mega_moe(
    l1_weights,
    l2_weights,
    mode: str = "w8a8",
    tile256: bool = True,
    *,
    l1_gate_up_same_lane: Optional[bool] = None,
) -> Tuple:
    """Transform quantized weights into the MegaMoE kernel layout.

    By default the SymmBuffer selection determines the weight layout:

      decode selected (explicit MEGAMOE_W8A8_DECODE_OPT_ENABLE=1, or auto when the
        recorded capacity is <= threshold) and this model shape has a compiled
        decode instance -> 7D pair32 [E, K/64, N/32, 2, 4, 16, 16] with the
        gate/up halves SEPARATED (what the decode phased tile consumes).
      otherwise          -> Marlin w6 [E, K/64, N/16, 4, 16, 16].

    The capacity hint comes from ``set_megamoe_w8a8_decode_opt_max_tokens`` (or a
    SymmBuffer that was created first). Without a hint, FP8 assumes a capacity
    of 256, and INT8 retains W6 unless decode is explicitly enabled.

    FP8 unified L1 uses the weight layout compiled for its shape. The
    same-lane layout interleaves 16 gate/up channels and carries a trailing
    singleton layout tag. L2 uses ordinary w6.

    Setting ``MEGAMOE_W8A8_DECODE_INTERLEAVE=1`` before import
    interleaves weights across experts. This requires fixed placement after
    packing. Do not swap individual experts after packing. For Step5 FP8
    (H4096, IH1536, 44 local experts) this selects the full-byte layout
    only, with COMPACT_CARRIER disabled. No FP8 table is needed.

    For V4.1 with any supported local expert count, the encoder
    checks both matrices for exact local FP8 tables. Matching layers use
    [E, K/64, N/32, 8, 1, 16, 16] or [E, K/64, N/32, 1, 8, 16, 16]
    (outside the six-bit palette). The forward pass reads only the first
    17/32 of this storage and reconstructs the original bytes before MMAC.
    Set ``MEGAMOE_W8A8_DECODE_GROUPED=0`` to skip this check and use the
    regular interleaved format [E, K/64, N/32, 4, 2, 16, 16], also used
    if either matrix fails. Six-bit eligibility is checked separately.

    Setting ``MEGAMOE_W8A8_DECODE_COMPACT_CARRIER=1`` before import lets FP8
    phased decode store a lossless compact payload inside the original pair32
    allocation. Tensor shapes and scale tensors stay compatible with loaders
    that attach a reshape of the packed storage to the model parameters.
    This mode requires fixed expert placement and parameter aliases used
    only for bookkeeping. The packed values are consumed by phased decode.

    Args:
      l1_weights: [E, 2*ih, K] FP8/INT8, bare or ``(weight, scale)`` tuple.
      l2_weights: [E, hidden, ih] FP8/INT8, bare or ``(weight, scale)`` tuple.
      l1_gate_up_same_lane: optional assertion of the compiled FP8 layout.

    ``mode="w4a8"`` switches to the W4A8 pack (u4 -> HIPC N32, no Marlin w6)
    and returns the same ``((w, sf), (w, sf))`` shape.

    WFP4A8 on gfx938 defaults to BF8 Packed8 for V4.1 and V4.2 with TILE256.
    Two trailing singleton dimensions identify the format.
    ``DG_EXPERIMENT_WFP4A8_PACKED8=0`` selects HIPC N32 for comparisons.

    Returns:
      ``((l1_w, l1_sf), (l2_w, l2_sf))`` for tuple inputs, or
      ``(l1_w, l2_w)`` for bare-tensor inputs.
    """
    if mode in ("w4a8", "wfp4a8"):
        if l1_gate_up_same_lane:
            raise ValueError("same-lane gate/up is only supported for unified FP8 weights")
        packed = _transform_w4a8_weights_for_mega_moe(l1_weights, l2_weights, tile256)
        if mode == "w4a8":
            if (
                w4a8_mls_build_enabled(tile256=tile256)
                and isinstance(packed[0], tuple)
                and isinstance(packed[1], tuple)
            ):
                l1_w, l1_sf = packed[0]
                l2_w, l2_sf = packed[1]
                mls_shape_ok = (
                    l1_w.dim() == 3
                    and l2_w.dim() == 3
                    and l1_w.shape[1] % 2 == 0
                    and l2_w.shape[1] == l1_w.shape[2] * 2
                    and l2_w.shape[2] * 2 == l1_w.shape[1] // 2
                    and (l1_w.shape[2] * 2) >= 256
                    and (l1_w.shape[2] * 2) % 256 == 0
                    and (l1_w.shape[1] // 2) >= 256
                    and (l1_w.shape[1] // 2) % 256 == 0
                )
                if (
                    mls_shape_ok
                    and l1_w.is_cuda
                    and l2_w.device == l1_w.device
                    and l1_sf is not None
                    and l2_sf is not None
                ):
                    w13_ob, w13s_ob, w2_ob, w2s_ob = _C.w4a8_mls_repack_weights(
                        l1_w, l1_sf, l2_w, l2_sf
                    )
                    return (w13_ob, w13s_ob), (w2_ob, w2s_ob)
            return packed
        if not tile256:
            return packed
        packed8 = os.environ.get("DG_EXPERIMENT_WFP4A8_PACKED8")
        if packed8 == "0":
            return packed

        l1_packed, l2_packed = (entry[0] if isinstance(entry, tuple) else entry for entry in packed)
        weight_shapes = (tuple(l1_packed.shape[1:]), tuple(l2_packed.shape[1:]))
        if (weight_shapes not in (((4608, 2560), (5120, 1152)), ((4096, 3072), (6144, 1024)))
                or not l1_packed.is_cuda or l2_packed.device != l1_packed.device):
            return packed
        props = torch.cuda.get_device_properties(l1_packed.device)
        if getattr(props, "gcnArchName", "").split(":", 1)[0] != "gfx938":
            return packed

        def pack8(entry):
            weight = entry[0] if isinstance(entry, tuple) else entry
            for chunk in weight.view(torch.uint8):
                # Each original dword stores k0..3 in its high nibbles
                # and k4..7 in its low nibbles.
                paired = chunk.view(-1, 4)
                first = ((paired & 0x70) >> 3) | (paired & 0x80)
                first = first.masked_fill(first == 0x80, 0)
                second = (
                    ((paired & 0x01) << 6)
                    | ((paired & 0x02) << 4)
                    | ((paired & 0x04) << 2)
                    | ((paired & 0x08) >> 3)
                )
                second = second.masked_fill(second == 0x01, 0)
                # Reversing the second dword also reverses its bytes.
                paired.copy_(first | second.flip(-1))
            weight = weight.unsqueeze(-1).unsqueeze(-1)
            return (weight, entry[1]) if isinstance(entry, tuple) else weight

        return pack8(packed[0]), pack8(packed[1])
    if mode != "w8a8":
        raise ValueError(f"mode must be 'w8a8', 'w4a8', or 'wfp4a8', got {mode!r}")

    l1_sf = l2_sf = None
    if isinstance(l1_weights, tuple):
        l1_weights, l1_sf = l1_weights
    if isinstance(l2_weights, tuple):
        l2_weights, l2_sf = l2_weights

    is_int8 = l1_weights.dtype == torch.int8
    has_capacity = not is_int8 or _DECODE_PHASED_MAX_TOKENS_HINT is not None
    force_decode = os.environ.get("MEGAMOE_W8A8_DECODE_OPT_ENABLE", "").strip() == "1"
    use_decode_pack = (
        (has_capacity or force_decode)
        and decode_phased_build_enabled()
        and _weight_shape_is_decode_capable(l1_weights, l2_weights)
    )

    fp8_weights = l1_weights.dtype == torch.float8_e4m3fn and l2_weights.dtype == torch.float8_e4m3fn
    can_pack_same_lane = getattr(_C, "_can_pack_fp8_unified_same_lane", None)
    if fp8_weights and not use_decode_pack and can_pack_same_lane is not None:
        compiled_same_lane = can_pack_same_lane(l1_weights.size(1), l1_weights.size(2))
        if l1_gate_up_same_lane is not None and l1_gate_up_same_lane != compiled_same_lane:
            raise ValueError(
                f"FP8 unified L1 uses l1_gate_up_same_lane={compiled_same_lane} for this shape. "
                "Omit l1_gate_up_same_lane to use the compiled layout."
            )
        l1_gate_up_same_lane = compiled_same_lane
    elif l1_gate_up_same_lane is None:
        l1_gate_up_same_lane = False

    if l1_gate_up_same_lane:
        if not fp8_weights:
            raise ValueError("same-lane gate/up requires FP8 weights")
        if use_decode_pack:
            raise ValueError("same-lane gate/up requires the unified LL/HT path. Disable phased decode before packing.")
        if l1_weights.size(1) % 256 != 0 or l1_weights.size(2) % 64 != 0:
            raise ValueError("same-lane gate/up requires L1 compatible with 256-column LL tiles and K64 packing")

    if use_decode_pack:
        # The decode tile consumes separated gate/up halves, so the weights and
        # their per-channel scales are packed as-is (NO granularity-8
        # interleave -- that is a w6-only convention).
        from deepgemm.group_gemm_weight_pack import pack_fp8_weight_pair32, pack_i8_weight_pair32
        grouped = _try_grouped_decode(l1_weights, l2_weights) if fp8_weights else None
        if grouped is not None:
            # Keep the full parameter shape for the model loader. The compact
            # view and original-byte view read the same signed indices.
            compact = _DECODE_COMPACT_CARRIER and all(w.size(3) == 8 for w in grouped)
            for w in grouped:
                shape = (*w.shape[:-1], 12 if compact else 16)
                w.untyped_storage()._deepgemm_decode_payload = (w.numel(), shape)
            if l1_sf is None and l2_sf is None:
                return grouped
            return (grouped[0], l1_sf), (grouped[1], l2_sf)

        pack = pack_i8_weight_pair32 if is_int8 else pack_fp8_weight_pair32
        l1_packed = pack(l1_weights.contiguous().clone())
        l2_packed = pack(l2_weights.contiguous().clone())
        # The Step5 layout uses all eight bits. Leave the existing compact
        # and grouped encoders unchanged, including their fallback behavior.
        interleave_raw = fp8_weights and _DECODE_INTERLEAVE and (
            _can_interleave_decode(l1_packed, l2_packed)
            or (not _DECODE_COMPACT_CARRIER
                and l1_packed.shape == (44, 64, 96, 2, 4, 16, 16)
                and l2_packed.shape == (44, 24, 128, 2, 4, 16, 16))
        )
        if _DECODE_COMPACT_CARRIER and not is_int8:
            compact_l1, compact_l2 = _compact_pair32(l1_packed, l2_packed, interleave_raw)
            if compact_l1 is not l1_packed:
                _store_compact_decode_payload(l1_packed, compact_l1)
                _store_compact_decode_payload(l2_packed, compact_l2)
                interleave_raw = False
        if interleave_raw:
            l1_packed = _C._pack_interleaved_decode(l1_packed, False)
            l2_packed = _C._pack_interleaved_decode(l2_packed, False)
            for packed in (l1_packed, l2_packed):
                packed.untyped_storage()._deepgemm_decode_payload = (packed.numel(), tuple(packed.shape))
        if l1_sf is None and l2_sf is None:
            return l1_packed, l2_packed
        return (l1_packed, l1_sf), (l2_packed, l2_sf)

    # Both FP8 and INT8 unified kernels consume w6. The generic contiguous
    # GEMM packers produce pair32 for the phased decode layout.
    from deepgemm.m_group_gemm import pack_int8_weight_w6_ll as marlin_pack

    granularity = 16 if l1_gate_up_same_lane else 8
    l1_w6 = marlin_pack(interleave_gate_up_weights(l1_weights, granularity=granularity))
    if l1_gate_up_same_lane:
        l1_w6 = l1_w6.unsqueeze(-1)
    if l1_sf is not None:
        l1_sf = interleave_gate_up_scales(l1_sf, granularity=granularity)
    l2_w6 = marlin_pack(l2_weights.contiguous().clone())

    if l1_sf is None and l2_sf is None:
        return l1_w6, l2_w6
    return (l1_w6, l1_sf), (l2_w6, l2_sf)


def _try_grouped_decode(l1: torch.Tensor, l2: torch.Tensor):
    pack = getattr(_C, "_pack_grouped_decode", None)
    if not (_DECODE_INTERLEAVE and _DECODE_GROUPED and pack is not None
            and l1.device == l2.device and l1.dim() == l2.dim() and l1.dim() in (3, 7)
            and 0 < l1.size(0) == l2.size(0) <= _DECODE_MAX_EXPERTS_PER_RANK
            and all(w.dtype == torch.float8_e4m3fn and w.is_cuda and w.is_contiguous()
                    and w.data_ptr() % 16 == 0 for w in (l1, l2))):
        return None
    if l1.dim() == 3:
        if l1.shape[1:] != (4608, 5120) or l2.shape[1:] != (5120, 2304):
            return None
    elif not (_can_interleave_decode(l1, l2) and l1.size(3) == 2):
        return None
    first = pack(l1)
    if first is None:
        return None
    second = pack(l2)
    return None if second is None else (first, second)


def _can_interleave_decode(l1: torch.Tensor, l2: torch.Tensor) -> bool:
    return (
        hasattr(_C, "_pack_interleaved_decode")
        and l1.dim() == l2.dim() == 7
        and l1.shape[0] == l2.shape[0] and 0 < l1.shape[0] <= _DECODE_MAX_EXPERTS_PER_RANK
        and l1.shape[1:3] == (80, 144) and l2.shape[1:3] == (36, 160)
        and l1.shape[3:] == l2.shape[3:]
        and l1.shape[3:] in ((2, 4, 16, 16), (4, 2, 16, 16))
    )


def _store_compact_decode_payload(carrier: torch.Tensor, packed: torch.Tensor) -> None:
    # Encode into separate buffers before writing either carrier. The forward
    # path reuses the detached prefix view without allocating or copying.
    storage = carrier.untyped_storage()
    payload = carrier.view(-1)[:packed.numel()].view(packed.shape).detach()
    payload.view(torch.uint8).copy_(packed.view(torch.uint8))
    storage._deepgemm_decode_payload = (carrier.numel(), tuple(packed.shape))
    carrier._deepgemm_decode_payload_view = payload


def _decode_payload(weight: torch.Tensor) -> torch.Tensor:
    payload = getattr(weight, "_deepgemm_decode_payload_view", None)
    if payload is not None:
        return payload
    # A reshape or .data alias can lose tensor attributes. The format marker
    # belongs to the backing storage and still identifies a full-size alias.
    layout = getattr(weight.untyped_storage(), "_deepgemm_decode_payload", None)
    if layout is None:
        return weight
    original_numel, shape = layout
    if (weight.dtype != torch.float8_e4m3fn or not weight.is_contiguous() or weight.storage_offset() != 0):
        raise ValueError("Decode storage requires a contiguous FP8 alias at offset zero")
    if tuple(weight.shape) == shape:
        return weight
    if weight.numel() != original_numel:
        raise ValueError("Decode storage requires the full weight alias")
    payload = weight.view(-1)[:math.prod(shape)].view(shape).detach()
    weight._deepgemm_decode_payload_view = payload
    return payload


def compact_fp8_decode_weights(
    l1: torch.Tensor, l2: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Losslessly shrink a pair of FP8 phased-decode weights at model load.

    Pass the packed weight tensors from `transform_weights_for_mega_moe`.
    The scales are unchanged. When both tensors can be encoded, their last
    pair32 dimension shrinks from 16 to 12. Otherwise return both inputs as-is.
    Use this with callers that can store the smaller tensors and keep expert
    placement fixed, since encoding can succeed on only some ranks.
    """
    original = l1, l2
    if _DECODE_COMPACT_CARRIER or _DECODE_INTERLEAVE:
        l1, l2 = _decode_payload(l1), _decode_payload(l2)
        compact_l1 = l1.ndim == 7 and l1.shape[-1] == 12
        compact_l2 = l2.ndim == 7 and l2.shape[-1] == 12
        if compact_l1 or compact_l2:
            if not (compact_l1 and compact_l2 and l1.shape[3:5] == l2.shape[3:5]):
                raise ValueError("Compact decode weights require matching L1 and L2 payloads")
            return l1, l2

    grouped = tuple(w.dim() == 7 and w.shape[3:] in ((8, 1, 16, 16), (1, 8, 16, 16))
                    for w in (l1, l2))
    if any(grouped) and not all(grouped):
        raise ValueError("Grouped decode weights require matching L1 and L2 payloads")
    pair = (l1, l2) if all(grouped) else None
    if pair is None and l1.dim() == 7:
        pair = _try_grouped_decode(l1, l2)
    if pair is not None:
        if any(w.size(3) != 8 for w in pair):
            return original
        # The explicit compact API returns independent, smaller allocations.
        def shrink(w):
            return w.view(-1)[:w.numel() // 4 * 3].view(*w.shape[:-1], 12).clone()

        return shrink(pair[0]), shrink(pair[1])

    interleave = _can_interleave_decode(l1, l2) and (_DECODE_INTERLEAVE or l1.size(3) == 4)
    result = _compact_pair32(l1, l2, interleave)
    # Preserve the caller's full aliases when the encoder rejected either
    # weight, even if _decode_payload produced different views above.
    return original if result[0] is l1 else result


def _compact_pair32(l1: torch.Tensor, l2: torch.Tensor, interleave: bool):
    original = l1, l2
    pack = getattr(_C, "_pack_decode_palette", None)
    if pack is None or any(
        weight.dtype != torch.float8_e4m3fn
        or not weight.is_cuda
        or not weight.is_contiguous()
        or weight.dim() != 7
        or (not interleave and weight.shape[-4:] != (2, 4, 16, 16))
        or weight.numel() == 0
        for weight in (l1, l2)
    ):
        return original

    compact_l1 = _C._pack_interleaved_decode(l1, True) if interleave else pack(l1)
    if compact_l1.size(-1) == 16:
        return original
    compact_l2 = _C._pack_interleaved_decode(l2, True) if interleave else pack(l2)
    if compact_l2.size(-1) == 16:
        return original
    return compact_l1, compact_l2


# DG_MEGA_TOPK_STATS=<dir>: per-call topk send histogram capture.
# Each fp8_mega_moe call appends (num_tokens, num_experts, bincount) rows;
# flushed every 512 calls to <dir>/topk_rank<r>_<seq>.pt. Summing the same
# call index across rank files yields the true per-expert recv counts.
_MEGA_TOPK_STATS_DIR = os.environ.get("DG_MEGA_TOPK_STATS", "")
_topk_stats_rows = []
_topk_stats_seq = 0


def _flush_topk_stats(sym_buffer: "SymmBuffer") -> None:
    global _topk_stats_seq
    if not _topk_stats_rows:
        return
    os.makedirs(_MEGA_TOPK_STATS_DIR, exist_ok=True)
    path = os.path.join(
        _MEGA_TOPK_STATS_DIR,
        f"topk_rank{sym_buffer.group.rank()}_{_topk_stats_seq}.pt",
    )
    torch.save(
        [(n, ne, c.cpu().to(torch.int32)) for n, ne, c in _topk_stats_rows],
        path,
    )
    _topk_stats_rows.clear()
    _topk_stats_seq += 1


import atexit as _atexit

_TOPK_STATS_RANK = [0]


def _flush_topk_stats_at_exit() -> None:
    if _topk_stats_rows:
        os.makedirs(_MEGA_TOPK_STATS_DIR, exist_ok=True)
        path = os.path.join(
            _MEGA_TOPK_STATS_DIR,
            f"topk_rank{_TOPK_STATS_RANK[0]}_{_topk_stats_seq}.pt",
        )
        torch.save(
            [(n, ne, c.cpu().to(torch.int32)) for n, ne, c in _topk_stats_rows],
            path,
        )


if _MEGA_TOPK_STATS_DIR:
    _atexit.register(_flush_topk_stats_at_exit)


_W4A8_SF_DIV16_CACHE: dict = {}
_W4A8_SF_DIV16_KEYS: list = []


def _w4a8_sf_div16(sf: torch.Tensor) -> torch.Tensor:
    """``sf / 16`` built once per weight tensor.

    The W4A8 kernel stores with DIV_ACC16=false, so it consumes /16 scales. The
    host used to rebuild those two tensors (2 elementwise kernels + 2
    allocations) on every launch; the weights only change at init, so cache them
    here instead. Keyed on the storage pointer + version counter so an in-place
    update of the caller's tensor still refreshes the copy. The cache holds a
    few entries (l1 and l2 scales are requested alternately, so a single slot
    would thrash and never hit).
    """
    ver = -1 if sf.is_inference() else sf._version
    key = (sf.data_ptr(), ver, tuple(sf.shape), sf.dtype)
    entry = _W4A8_SF_DIV16_CACHE.get(key)
    if entry is not None:
        sf_ref, cached = entry
        if sf_ref() is sf:
            if os.environ.get("DG_SF_DIV16_LOG") == "1":
                print(f"[sf_div16] HIT  ptr={key[0]:#x} ver={key[1]}", flush=True)
            return cached
        _W4A8_SF_DIV16_CACHE.pop(key, None)
    div = (sf / 16.0).contiguous()
    _W4A8_SF_DIV16_CACHE[key] = (weakref.ref(sf), div)
    _W4A8_SF_DIV16_KEYS.append(key)
    while len(_W4A8_SF_DIV16_KEYS) > 4:
        _W4A8_SF_DIV16_CACHE.pop(_W4A8_SF_DIV16_KEYS.pop(0), None)
    if os.environ.get("DG_SF_DIV16_LOG") == "1":
        print(f"[sf_div16] MISS ptr={key[0]:#x} ver={key[1]}", flush=True)
    return div


def _w4a8_sf_div16_pair(l1_sf: torch.Tensor, l2_sf: torch.Tensor):
    """(l1/16, l2/16) for the launcher, or (None, None) to make it divide.

    DG_SF_DIV16_OFF=1 keeps the old behaviour (host divides on every launch) so
    the two paths can be A/B'd without rebuilding.
    """
    if os.environ.get("DG_SF_DIV16_OFF") == "1":
        return None, None
    return _w4a8_sf_div16(l1_sf), _w4a8_sf_div16(l2_sf)


_W4A8_MLS_REPACK_CACHE: dict = {}
_W4A8_MLS_REPACK_KEYS: list = []


def _w4a8_mls_repack_cached(
    l1_w: torch.Tensor, l1_sf: torch.Tensor,
    l2_w: torch.Tensor, l2_sf: torch.Tensor,
):
    """Fallback one-time repack cache when 3D HIPC N32 weights are passed to MLS."""
    key = (
        l1_w.data_ptr(), -1 if l1_w.is_inference() else l1_w._version, tuple(l1_w.shape),
        l1_sf.data_ptr(), -1 if l1_sf.is_inference() else l1_sf._version,
        l2_w.data_ptr(), -1 if l2_w.is_inference() else l2_w._version, tuple(l2_w.shape),
        l2_sf.data_ptr(), -1 if l2_sf.is_inference() else l2_sf._version,
    )
    entry = _W4A8_MLS_REPACK_CACHE.get(key)
    if entry is not None:
        refs, cached = entry
        if (refs[0]() is l1_w and refs[1]() is l1_sf
                and refs[2]() is l2_w and refs[3]() is l2_sf):
            return cached
        _W4A8_MLS_REPACK_CACHE.pop(key, None)
    repacked = _C.w4a8_mls_repack_weights(l1_w, l1_sf, l2_w, l2_sf)
    _W4A8_MLS_REPACK_CACHE[key] = (
        (weakref.ref(l1_w), weakref.ref(l1_sf), weakref.ref(l2_w), weakref.ref(l2_sf)),
        repacked,
    )
    _W4A8_MLS_REPACK_KEYS.append(key)
    while len(_W4A8_MLS_REPACK_KEYS) > 4:
        _W4A8_MLS_REPACK_CACHE.pop(_W4A8_MLS_REPACK_KEYS.pop(0), None)
    return repacked


def _w4a8_mega_moe(
    y: torch.Tensor,
    l1_weights,
    l2_weights,
    sym_buffer: "SymmBuffer",
    activation_clamp: float,
    fast_math: bool,
    is_int8: bool,
    l1_weights_sf: Optional[torch.Tensor],
    l2_weights_sf: Optional[torch.Tensor],
    num_experts: Optional[int],
    num_topk: Optional[int],
):
    """W4A8 arm of fp8_mega_moe with a small-token BM heuristic.

    The host defaults to grid = 3 x device CU (up to 240 CTAs), overridable
    with W4A8_GRID. W4A8_NDISP sets the runtime dispatch CTA count (default 48).
    E/P split is also runtime; L1 quant groups remain specialized, L2 tail is
    48, and spin diagnostics are disabled.

    H=5120/IH=2304/topk=6 with 8 ranks and 384 experts selects BM16 for
    actual local T<=96 (including zero); otherwise BM64. Buffer capacity
    does not affect this choice. W4A8_BM=16/32/64 overrides the heuristic;
    16/32 support this H/IH/topk with grid=64/dispatch=2 and per-token scales.
    Grid, NGROUP and pre-pull overrides apply only to BM64. W4A8_L1_LAYOUT
    defaults to tile256 (all BMs); plain is also supported for BM16/32 and
    requires weights AND scales from transform_weights_for_mega_moe(tile256=False).
    The selector must match the supplied packing; launch does not repack.
    """
    if not hasattr(_C, "w4a8_mega_moe"):
        raise RuntimeError(
            "W4A8 MegaMoE is not in this build. Rebuild without "
            "DG_MEGA_BUILD_W4A8=0."
        )
    if getattr(sym_buffer, "mode", "w8a8") != "w4a8":
        raise RuntimeError(
            "W4A8 launch needs a SymmBuffer created with mode='w4a8' "
            "(its local layout carries the per-CTA L2 tile and L1 park areas)."
        )
    if is_int8:
        raise ValueError(
            "mode='w4a8' consumes packed u4 weights; do not also pass is_int8=True"
        )

    if isinstance(l1_weights, tuple):
        l1_weights, l1_weights_sf = l1_weights
    if isinstance(l2_weights, tuple):
        l2_weights, l2_weights_sf = l2_weights
    if num_experts is None:
        num_experts = sym_buffer.num_experts
    if num_topk is None:
        num_topk = sym_buffer.num_topk
    if l1_weights_sf is None or l2_weights_sf is None:
        raise ValueError(
            "weight scales required: pass (w, sf) tuples or *_sf kwargs"
        )
    mls = getattr(sym_buffer, "_w4a8_mls", None)
    if mls is not None:
        if num_experts != sym_buffer.num_experts or num_topk != sym_buffer.num_topk:
            raise ValueError("W4A8 MLS launch must match the buffer expert/topk configuration")
        if l1_weights.dim() == 5 and l2_weights.dim() == 5:
            mls.launch(
                y, l1_weights, l2_weights, l1_weights_sf, l2_weights_sf,
                activation_clamp, fast_math,
            )
            return
        if l1_weights.dim() == 3 and l2_weights.dim() == 3:
            w13_ob, w13s_ob, w2_ob, w2s_ob = _w4a8_mls_repack_cached(
                l1_weights, l1_weights_sf, l2_weights, l2_weights_sf
            )
            mls.launch(
                y, w13_ob, w2_ob, w13s_ob, w2s_ob,
                activation_clamp, fast_math,
            )
            return
        raise ValueError(
            "W4A8 MLS expects 5D U1_OFFSET_BIN or 3D HIPC N32 weights from "
            "transform_weights_for_mega_moe(mode='w4a8')"
        )

    if l1_weights.dim() == 5 or l2_weights.dim() == 5:
        raise RuntimeError(
            "5D U1_OFFSET_BIN W4A8 weights were packed for W4A8 MLS, but this "
            "SymmBuffer was built for the legacy HIPC N32 path. Make sure "
            "DG_W4A8_MLS / W4A8_BM / set_megamoe_w4a8_mls_max_tokens match "
            "between transform_weights_for_mega_moe and SymmBuffer creation."
        )
    if l1_weights.dim() != 3 or l2_weights.dim() != 3:
        raise ValueError(
            "W4A8 weights must be the [E, N, K/2] HIPC N32 tensors returned by "
            "transform_weights_for_mega_moe(mode='w4a8')"
        )

    hang_fix = getattr(sym_buffer, "_w4a8_hang_fix", None)
    if hang_fix is not None:
        if num_experts != sym_buffer.num_experts or num_topk != sym_buffer.num_topk:
            raise ValueError("W4A8_HANG_FIX launch must match the buffer expert/topk configuration")
        hang_fix.launch(y, l1_weights, l2_weights,
                        _w4a8_sf_div16(l1_weights_sf), _w4a8_sf_div16(l2_weights_sf),
                        activation_clamp, fast_math)
        return

    _C.w4a8_mega_moe(
        y,
        l1_weights,
        l2_weights,
        l1_weights_sf,
        l2_weights_sf,
        sym_buffer.buffer,
        sym_buffer.local_buffer,
        sym_buffer.handle.buffer_ptrs,
        sym_buffer.handle.signal_ptrs,
        sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        num_experts,
        num_topk,
        activation_clamp,
        fast_math,
        *_w4a8_sf_div16_pair(l1_weights_sf, l2_weights_sf),
    )


def _wfp4a8_mega_moe(
    y: torch.Tensor,
    l1_weights,
    l2_weights,
    sym_buffer: "SymmBuffer",
    activation_clamp: float,
    fast_math: bool,
    is_int8: bool,
    l1_weights_sf: Optional[torch.Tensor],
    l2_weights_sf: Optional[torch.Tensor],
    num_experts: Optional[int],
    num_topk: Optional[int],
):
    """WFP4A8 (FP4 E2M1 weights, FP8 E4M3 activations) arm of fp8_mega_moe.

    Consumes HIPC N32 + TILE256 packed weights and raw per-output-channel
    FP32 scales. BF8 Packed8 has two trailing singleton dimensions.
    """
    if not hasattr(_C, "wfp4a8_mega_moe"):
        raise RuntimeError(
            "WFP4A8 MegaMoE is not in this build. Rebuild without "
            "DG_MEGA_BUILD_WFP4A8=0."
        )
    if getattr(sym_buffer, "mode", "w8a8") != "wfp4a8":
        raise RuntimeError(
            "WFP4A8 launch needs a SymmBuffer created with mode='wfp4a8'."
        )
    if is_int8:
        raise ValueError(
            "mode='wfp4a8' uses FP8 E4M3 activations with FP4 weights; do not pass is_int8=True"
        )

    if isinstance(l1_weights, tuple):
        l1_weights, l1_weights_sf = l1_weights
    if isinstance(l2_weights, tuple):
        l2_weights, l2_weights_sf = l2_weights
    if num_experts is None:
        num_experts = sym_buffer.num_experts
    if num_topk is None:
        num_topk = sym_buffer.num_topk
    if l1_weights_sf is None or l2_weights_sf is None:
        raise ValueError(
            "weight scales required: pass (w, sf) tuples or *_sf kwargs"
        )
    if (getattr(l1_weights, "_megamoe_experimental_repacked", False)
            or getattr(l2_weights, "_megamoe_experimental_repacked", False)):
        raise ValueError("Old experimental packed8 weights must be repacked from the original FP4 codes")

    _C.wfp4a8_mega_moe(
        y,
        l1_weights,
        l2_weights,
        l1_weights_sf,
        l2_weights_sf,
        sym_buffer.buffer,
        sym_buffer.local_buffer,
        sym_buffer.handle.buffer_ptrs,
        sym_buffer.handle.signal_ptrs,
        sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        num_experts,
        num_topk,
        activation_clamp,
        fast_math,
    )


def fp8_mega_moe(
    y: torch.Tensor,                    # [num_tokens, hidden] BF16 output
    l1_weights,                         # (w6, sf) tuple or bare w6 tensor
    l2_weights,                         # (w6, sf) tuple or bare w6 tensor
    sym_buffer: SymmBuffer,
    activation_clamp: float = 10.0,
    fast_math: bool = True,
    is_int8: bool = False,
    l1_weights_sf: Optional[torch.Tensor] = None,
    l2_weights_sf: Optional[torch.Tensor] = None,
    num_experts: Optional[int] = None,
    num_topk: Optional[int] = None,
    tokens_all_ranks: int = -1,
    mode: str = "w8a8",
):
    """Launch fused FP8/INT8 MegaMoE (unified LL/HT entry).

    NV-style single entry for all token counts: the C++ launcher picks
    the GEMM family and block-M from the expected tokens per expert --
    expected >= DG_MEGA_HT_EXPECTED (default 24, equivalent to the old
    DG_MEGA_HT_THRESHOLD=192 capacity gate on the 8-rank shape) selects
    the HT family (BM64/BM128), below selects LL (BM16/32).  Selection
    is receiver-local: ranks may pick different families/tiles under
    imbalanced loads. Both families use the same per-shape weight layout.
    Pack the original weights with ``transform_weights_for_mega_moe``.
    Same-lane FP8 L1 weights must keep the trailing singleton layout tag.

    Config-selection token source (for expected tokens/expert):
      - tokens_all_ranks >= 0: exact cross-rank token total (explicit).
      - DG_MEGA_CFG_ALLGATHER=1: gathered automatically inside this call.
      - default: this rank's actual num_tokens (same as NV).
      - DG_MEGA_CFG_ACTUAL=0: num_max_tokens_per_rank (capacity upper bound).

    Compatible W8A8 FP8 HT tiles use full-row dynamic activation
    quantization. LL uses dynamic group scales. Supported unified FP8
    shapes return INT8 combine data across LL and HT. Requesting fixed L1 scales via
    MEGAMOE_W8A8_FIXED_SCALE_ENABLE=1 or FP8 return via
    MEGAMOE_W8A8_COMBINE_INT8_RETURN=0 emits a warning.

    Args:
      y:               output [num_tokens, hidden] BF16
      l1_weights:      packed gate/up projection from transform_weights_for_mega_moe.
                       Pass a (weight, scale) tuple or supply l1_weights_sf explicitly.
      l2_weights:      packed down projection and its scales, using the same argument convention.
      sym_buffer:      SymmBuffer (HIP IPC symmetric buffer); num_experts
                       and num_topk are taken from it unless overridden
      activation_clamp: SwiGLU input clamp (default 10.0; inf = no clamp).
                       Gate is upper-clamped; up is clamped symmetrically.
      fast_math:       use fast math (expf, fast_rcp), including the
                       specialized SwiGLU path on compatible HT tiles
      is_int8:         if True, use W8A8-INT8 (int8 MMA + int8 quant);
                       if False, use W8A8-FP8 (fp8 MMA + fp8 quant)
      l1_weights_sf:   per-channel scale [E_per_rank, 2*ih] FP32
                       (only needed with bare-tensor weights)
      l2_weights_sf:   per-channel scale [E_per_rank, hidden] FP32
      num_experts:     total experts across all ranks
                       (default: sym_buffer.num_experts)
      num_topk:        top-k value (default: sym_buffer.num_topk)
      mode:            "w8a8" (default) or "w4a8". The W4A8 path consumes the
                       HIPC N32 packed weights from
                       ``transform_weights_for_mega_moe(mode="w4a8")`` and
                       requires a SymmBuffer built with ``mode="w4a8"``.
                       The W4A8 BM=64 fused kernel uses the same BF16 gate/up
                       rounding, input clamp and ``fast_math`` selection as
                       the W8A8 SwiGLU helper.
    """
    if mode == "w4a8":
        _w4a8_mega_moe(
            y, l1_weights, l2_weights, sym_buffer,
            activation_clamp, fast_math,
            is_int8, l1_weights_sf, l2_weights_sf, num_experts, num_topk,
        )
        return
    if mode == "wfp4a8":
        _wfp4a8_mega_moe(
            y, l1_weights, l2_weights, sym_buffer,
            activation_clamp, fast_math,
            is_int8, l1_weights_sf, l2_weights_sf, num_experts, num_topk,
        )
        return
    if mode != "w8a8":
        raise ValueError(f"mode must be 'w8a8', 'w4a8', or 'wfp4a8', got {mode!r}")

    if isinstance(l1_weights, tuple):
        l1_weights, l1_weights_sf = l1_weights
    if isinstance(l2_weights, tuple):
        l2_weights, l2_weights_sf = l2_weights
    if _DECODE_COMPACT_CARRIER or _DECODE_INTERLEAVE:
        l1_weights = _decode_payload(l1_weights)
        l2_weights = _decode_payload(l2_weights)
    if num_experts is None:
        num_experts = sym_buffer.num_experts
    if num_topk is None:
        num_topk = sym_buffer.num_topk
    assert l1_weights_sf is not None and l2_weights_sf is not None, \
        "weight scales required: pass (w, sf) tuples or *_sf kwargs"
    # The decode backend consumes the 7D pair32 packing (selected by the same
    # capacity/env+shape predicate inside transform_weights_for_mega_moe), the
    # unified flow the Marlin w6 packing.  A mismatch means the buffer and the
    # weight pack saw different env/capacity/shape state -- catch it here
    # instead of launching on garbage.
    decode_buffer = bool(getattr(sym_buffer, "decode", False))
    pair32_weights = (l1_weights.dim() == 7 and l2_weights.dim() == 7)
    if pair32_weights and not decode_buffer:
        raise RuntimeError(
            "pair32 (7D) MegaMoE weights were packed for the decode phased "
            "kernel, but this SymmBuffer has no decode tail. Make sure "
            "MEGAMOE_W8A8_DECODE_OPT_ENABLE / MEGAMOE_W8A8_DECODE_OPT_THRESHOLD, "
            "num_max_tokens_per_rank and the model shape / topk / expert count "
            "match between SymmBuffer creation and weight packing, or re-pack "
            "with MEGAMOE_W8A8_DECODE_OPT_ENABLE=0 for the unified LL/HT path.")
    if (not pair32_weights) and decode_buffer:
        print("[megamoe] decode SymmBuffer with w6 (6D) weights: falling back "
              "to the unified LL path.  If the weights were packed before the "
              "SymmBuffer existed, call set_megamoe_w8a8_decode_opt_max_tokens() with "
              "the same capacity beforehand (or create the SymmBuffer first).",
              flush=True)
    if tokens_all_ranks < 0 and _MEGA_CFG_ALLGATHER:
        tokens_all_ranks = _gather_tokens_all_ranks(
            sym_buffer, y.size(0))
    if _MEGA_TOPK_STATS_DIR:
        _TOPK_STATS_RANK[0] = sym_buffer.group.rank()
        idx = sym_buffer.topk_idx[: y.size(0)].reshape(-1)
        counts = torch.bincount(idx[idx >= 0], minlength=num_experts)
        _topk_stats_rows.append((y.size(0), num_experts, counts))
        if len(_topk_stats_rows) >= 512:
            _flush_topk_stats(sym_buffer)
    _C.fp8_mega_moe(
        y,
        l1_weights,
        l2_weights,
        l1_weights_sf,
        l2_weights_sf,
        sym_buffer.buffer,
        sym_buffer.local_buffer,
        sym_buffer.handle.buffer_ptrs,
        sym_buffer.handle.signal_ptrs,
        sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        num_experts,
        num_topk,
        activation_clamp,
        fast_math,
        is_int8,
        tokens_all_ranks,
        decode_buffer,
    )


def mega_moe_preprocess(
    x_bf16: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    sym_buffer: "SymmBuffer",
    num_tokens: int,
    is_int8: bool = False,
    mode: str = "w8a8",
):
    """Fused bf16 -> FP8/INT8 channelwise quantization + topk copy into sym buffer.

    Replaces the separate PyTorch quantization + copy_ calls with a single
    HIP kernel (mega_moe_preprocess_kernel) that:
      1. Computes per-row amax and scale (amax / 448.0 for FP8, amax / 127.0 for INT8)
      2. Quantizes bf16 input to FP8 e4m3fn or signed INT8
      3. Copies topk_idx and topk_weights into sym buffer
      4. Writes quantized data, scale, topk into sym_buffer directly

    Args:
      x_bf16:       input [num_tokens, hidden] BF16
      topk_idx:     [num_tokens, topk] int64 or int32
      topk_weights: [num_tokens, topk] float32 or bfloat16
      sym_buffer:   SymmBuffer (HIP IPC symmetric buffer)
      num_tokens:   number of tokens to process
      is_int8:      if True, quantize to signed INT8 (W8A8-INT8);
                    if False, quantize to FP8 E4M3 (W8A8-FP8)
      mode:         "w8a8" (default) or "w4a8". The W4A8 path uses its own
                    kernel: scale = max(amax, 1e-4) / 127 with nearbyintf
                    rounding, which differs from the W8A8 is_int8 constants
                    (1e-6 / rintf) -- do not substitute one for the other.
    """
    if mode == "w4a8":
        if not hasattr(_C, "mega_moe_preprocess_int8"):
            raise RuntimeError(
                "W4A8 MegaMoE is not in this build. Rebuild without "
                "DG_MEGA_BUILD_W4A8=0."
            )
        if getattr(sym_buffer, "mode", "w8a8") != "w4a8":
            raise RuntimeError(
                "mega_moe_preprocess(mode='w4a8') needs a SymmBuffer created "
                "with mode='w4a8'; writing INT8 activations into the W8A8 "
                "buffer would silently feed FP8-scaled data to the kernel."
            )
        mls = getattr(sym_buffer, "_w4a8_mls", None)
        if mls is not None:
            mls.preprocess(x_bf16, topk_idx, topk_weights, int(num_tokens))
            return
        hang_fix = getattr(sym_buffer, "_w4a8_hang_fix", None)
        if hang_fix is not None:
            # Prepare waits for peer retirement before preprocessing overwrites
            # this slot's inputs. Launch consumes the same selected slot.
            sym_buffer = hang_fix.begin()
        _C.mega_moe_preprocess_int8(
            x_bf16,
            topk_idx,
            topk_weights,
            sym_buffer.x,
            sym_buffer.x_sf,
            sym_buffer.topk_idx,
            sym_buffer.topk_weights,
            int(num_tokens),
        )
        return
    if mode == "wfp4a8":
        if not hasattr(_C, "mega_moe_preprocess_fp8"):
            raise RuntimeError(
                "WFP4A8 MegaMoE is not in this build. Rebuild without "
                "DG_MEGA_BUILD_WFP4A8=0."
            )
        if getattr(sym_buffer, "mode", "w8a8") != "wfp4a8":
            raise RuntimeError(
                "mega_moe_preprocess(mode='wfp4a8') needs a SymmBuffer created "
                "with mode='wfp4a8'."
            )
        _C.mega_moe_preprocess_fp8(
            x_bf16,
            topk_idx,
            topk_weights,
            sym_buffer.x,
            sym_buffer.x_sf,
            sym_buffer.topk_idx,
            sym_buffer.topk_weights,
            int(num_tokens),
        )
        return
    if mode != "w8a8":
        raise ValueError(f"mode must be 'w8a8', 'w4a8', or 'wfp4a8', got {mode!r}")

    rows = int(num_tokens)
    _C.mega_moe_preprocess(
        x_bf16,
        topk_idx,
        topk_weights,
        sym_buffer.x,
        sym_buffer.x_sf,
        sym_buffer.topk_idx,
        sym_buffer.topk_weights,
        rows,
        is_int8,
    )
