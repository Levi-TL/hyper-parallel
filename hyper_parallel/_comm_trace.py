# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Per-collective byte accounting for simulated runs.

A simulated run keeps compute real and makes collectives local no-ops, which
means a collective's cost stops being bounded by the interconnect and starts
being bounded by the allocator. Under the fake backend a gather is usually
implemented by copying the local input ``group_size`` times, so the request size
is ``group_size x tensor bytes``: constant for a correct shard -> full-tensor
gather, and proportional to ``world_size`` for a gather over an
already-replicated tensor.

That second case is the one that decides whether a simulation can reach very
large worlds, and it is invisible in the log - the run either dies with an
allocator error much later or, worse, reports an inflated peak that looks like
a real requirement. This module makes it visible two ways:

* ``HP_COMM_TRACE=1`` records ``(op, group_size) -> calls, bytes, max request``
  and prints the largest entries at the end of the run;
* a hard ceiling (``max_bytes``) turns the first oversized request into an
  immediate error that names the operator and the arithmetic.

The ceiling defaults to off: it is a diagnostic, and a simulation whose whole
purpose is "how much would this need" must not refuse to measure. Turn it on
when hunting an OOM, or set ``dry_run.max_collective_bytes`` to make it policy.
"""

import functools
import logging
import os
import threading
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

ENV_FLAG = "HP_COMM_TRACE"

#: Public c10d entry points. Everything in the repository calls these through
#: the module object (``dist.all_gather``), so patching attributes works.
_C10D_FUNCTIONS = (
    "all_gather",
    "all_gather_into_tensor",
    "all_gather_object",
    "all_reduce",
    "broadcast",
    "all_to_all_single",
    "reduce_scatter_tensor",
)

#: DTensor's functional collectives take a different path into the same
#: backends and would otherwise be invisible.
_FUNCTIONAL_FUNCTIONS = (
    "all_gather_tensor",
    "all_reduce",
    "all_to_all_single",
    "reduce_scatter_tensor",
)

_LOCK = threading.Lock()
_INSTALLED = False
_STATS: Dict[Tuple[str, int], Dict[str, int]] = {}
_MAX_BYTES: int | None = None


def _tensor_bytes(value: Any, depth: int = 0) -> List[int]:
    """Collect ``numel * element_size`` for every tensor reachable in value."""
    if depth > 2:
        return []
    try:
        import torch
    except ImportError:
        return []

    if isinstance(value, torch.Tensor):
        return [value.numel() * value.element_size()]
    if isinstance(value, (list, tuple)):
        sizes: List[int] = []
        for item in value:
            sizes.extend(_tensor_bytes(item, depth + 1))
        return sizes
    return []


def _group_size(group: Any) -> int:
    """Return the world size of a process group, defaulting to the global one."""
    try:
        import torch.distributed as dist

        return dist.get_world_size(group=group)
    except Exception:  # pylint: disable=broad-exception-caught
        return -1


def _record(op: str, args: tuple, kwargs: dict) -> None:
    """Accumulate one call and enforce the ceiling."""
    sizes: List[int] = []
    for value in args:
        sizes.extend(_tensor_bytes(value))
    for value in kwargs.values():
        sizes.extend(_tensor_bytes(value))
    if not sizes:
        return

    request = max(sizes)
    group = kwargs.get("group")
    if group is None and len(args) >= 3 and not isinstance(args[2], int):
        group = args[2]
    size = _group_size(group)

    with _LOCK:
        entry = _STATS.setdefault((op, size), {"calls": 0, "bytes": 0, "max": 0})
        entry["calls"] += 1
        entry["bytes"] += sum(sizes)
        entry["max"] = max(entry["max"], request)

    if _MAX_BYTES is not None and request > _MAX_BYTES:
        raise RuntimeError(
            f"Collective '{op}' requests {request / 2**30:.2f} GiB on a group of "
            f"{size} rank(s), above the configured ceiling of "
            f"{_MAX_BYTES / 2**30:.2f} GiB. A correct shard-to-full gather costs "
            "the full tensor regardless of world size; a request that scales "
            "with world_size usually means the gather runs on an "
            "already-replicated tensor. Shard the tensor (or raise "
            "dry_run.max_collective_bytes if the ceiling is simply too low)."
        )


def _wrap(module: Any, name: str, label: str) -> None:
    original = getattr(module, name, None)
    if original is None or getattr(original, "_hp_comm_traced", False):
        return

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        _record(label, args, kwargs)
        return original(*args, **kwargs)

    wrapper._hp_comm_traced = True  # pylint: disable=protected-access
    setattr(module, name, wrapper)


def install(max_bytes: int | None = None) -> bool:
    """Install the accounting hooks once per process.

    Args:
        max_bytes: Optional ceiling for a single collective request. ``None``
            keeps accounting only.

    Returns:
        True when the hooks are in place.
    """
    global _INSTALLED, _MAX_BYTES  # pylint: disable=global-statement

    if max_bytes is not None:
        _MAX_BYTES = int(max_bytes)
    if _INSTALLED:
        return True

    try:
        import torch.distributed as dist
    except ImportError:
        logger.warning("torch is not installed; collective accounting is off.")
        return False

    for name in _C10D_FUNCTIONS:
        _wrap(dist, name, f"c10d.{name}")

    try:
        from torch.distributed import _functional_collectives as fc

        for name in _FUNCTIONAL_FUNCTIONS:
            _wrap(fc, name, f"functional.{name}")
    except ImportError:
        pass

    _INSTALLED = True
    logger.info(
        "Collective accounting enabled%s.",
        "" if _MAX_BYTES is None else f" (ceiling {_MAX_BYTES / 2**30:.2f} GiB)",
    )
    return True


def enabled_by_env() -> bool:
    """Whether ``HP_COMM_TRACE`` asks for accounting in this process."""
    return os.environ.get(ENV_FLAG, "").strip().lower() in ("1", "true", "yes")


def report(top: int = 12) -> None:
    """Log the largest collectives, biggest single request first."""
    if not _STATS:
        logger.info(
            "Collective accounting: no collective carried tensors through the "
            "traced entry points."
        )
        return

    rows = sorted(_STATS.items(), key=lambda kv: kv[1]["max"], reverse=True)
    logger.warning(
        "Collective accounting (top %d by largest single request; "
        "a request near 'group_size x shard' is a correct gather, one near "
        "'group_size x full tensor' is not):",
        min(top, len(rows)),
    )
    for (op, size), entry in rows[:top]:
        logger.warning(
            "  %-34s group=%-6s calls=%-7d total=%8.2f GiB  max_request=%8.2f GiB",
            op,
            size,
            entry["calls"],
            entry["bytes"] / 2**30,
            entry["max"] / 2**30,
        )


def reset() -> None:
    """Drop accumulated statistics (tests and multi-run processes)."""
    with _LOCK:
        _STATS.clear()
