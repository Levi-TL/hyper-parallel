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
"""Opt-in per-stage device memory tracing.

A single ``max_memory_allocated`` number for a whole step cannot say which part
of the step needed the memory, and a fake run exists precisely to be compared
against a real one --- so the comparison has to be made at the same control
point, and a gap has to be attributed to parameters, gradients, optimizer state
or the rest.

``HP_MEM_TRACE=1`` makes every call site log the allocator's current, peak and
reserved bytes plus a breakdown of what the trainer holds live at that moment.
The breakdown is a live-object sum, not an allocator dump: it names the
category, which is what decides whether a gap is a configuration difference or
a leak.

The trace is off by default and costs one environment lookup per call site.
"""

__all__ = ["TRACE_ENV", "mem_breakdown", "mem_trace", "mem_trace_enabled"]

import logging
import os
from typing import Any

import torch

#: Environment variable that switches the trace on.
TRACE_ENV = "HP_MEM_TRACE"

#: Bytes per GiB, for readable log lines.
GIB = float(1024 ** 3)

logger = logging.getLogger(__name__)


def mem_trace_enabled() -> bool:
    """Report whether memory stage tracing is switched on."""
    return bool(os.environ.get(TRACE_ENV))


def _device_api() -> Any:
    """Return the torch device module for the current device, or ``None``.

    Imported lazily: this module is used from the trainer, which imports the
    runtime helpers itself, so a module-level import would close a cycle.
    """
    try:
        from hyper_parallel.trainer.runtime.device import get_device_type, get_torch_device

        if get_device_type() == "cpu":
            return None
        return get_torch_device()
    except Exception:  # pylint: disable=broad-except  # tracing must never break a run
        return None


def mem_trace(stage: str, **fields: Any) -> None:
    """Log this rank's allocator state for ``stage``, when tracing is enabled.

    Warning level on purpose: the interesting runs are the ones whose logger
    drops ``info``, and an out-of-memory run is exactly one of those.

    Args:
        stage: Short dotted stage name, e.g. ``"step.backward_done"``.
        **fields: Extra ``key=value`` pairs worth correlating across ranks.
    """
    if not mem_trace_enabled():
        return
    api = _device_api()
    if api is None:
        return

    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    detail = " ".join(f"{key}={value}" for key, value in fields.items())
    logger.warning(
        "[mem-trace] rank=%s stage=%s allocated=%.2fGiB peak=%.2fGiB reserved=%.2fGiB %s",
        rank,
        stage,
        api.memory_allocated() / GIB,
        api.max_memory_allocated() / GIB,
        api.memory_reserved() / GIB,
        detail,
    )


def _tensor_bytes(value: Any) -> int:
    """Return the device bytes a tensor, or a DTensor-like wrapper, occupies."""
    if value is None:
        return 0
    local = value.to_local() if hasattr(value, "to_local") else value
    if not isinstance(local, torch.Tensor) or local.device.type == "meta":
        return 0
    return local.numel() * local.element_size()


def _parameters_bytes(model: Any) -> tuple[int, int]:
    """Sum this rank's parameter and gradient bytes."""
    params = 0
    grads = 0
    try:
        iterator = model.parameters()
    except AttributeError:
        return 0, 0
    for param in iterator:
        params += _tensor_bytes(param)
        grads += _tensor_bytes(getattr(param, "grad", None))
    return params, grads


def _state_tensors_bytes(state: Any) -> int:
    """Sum the tensor bytes held in one optimizer's ``state`` mapping."""
    total = 0
    if not isinstance(state, dict):
        return 0
    for param_state in state.values():
        if isinstance(param_state, dict):
            for value in param_state.values():
                total += _tensor_bytes(value)
    return total


def _optimizer_state_bytes(optimizer: Any, depth: int = 0) -> int:
    """Sum the bytes the optimizer keeps in its own state.

    Walks the wrappers a Trainer can hand over instead of assuming one shape: a
    chain of leaves, a mixed-precision wrapper around one leaf, and the fp32 main
    copy a mixed-precision wrapper keeps beside it. The main copy has to be
    counted on the wrapper itself --- it is the largest single term in a
    ``fp32_main_params`` run and the wrapper's inner optimizer knows nothing
    about it.
    """
    if optimizer is None or depth > 4:
        return 0

    total = 0
    leaves = getattr(optimizer, "chained_optimizers", None)
    if leaves:
        total += sum(_optimizer_state_bytes(leaf, depth + 1) for leaf in leaves)
    else:
        inner = getattr(optimizer, "optimizer", None)
        if inner is not None and inner is not optimizer:
            total += _optimizer_state_bytes(inner, depth + 1)
        total += _state_tensors_bytes(getattr(optimizer, "state", None))

    main_params = getattr(optimizer, "_main_param_by_fqn", None)
    if isinstance(main_params, dict):
        total += sum(_tensor_bytes(value) for value in main_params.values())
    return total


def mem_breakdown(tag: str, model: Any = None, optimizer: Any = None) -> None:
    """Log the trainer's live device bytes, split by what they belong to.

    Args:
        tag: Where in the step this sample was taken.
        model: Model whose parameters and gradients to sum.
        optimizer: Optimizer whose state to sum; wrappers are walked.
    """
    if not mem_trace_enabled():
        return
    api = _device_api()
    if api is None:
        return

    params, grads = _parameters_bytes(model)
    opt_state = _optimizer_state_bytes(optimizer)
    allocated = api.memory_allocated()
    known = params + grads + opt_state
    logger.warning(
        "[mem-trace] tag=%s params=%.2fGiB grads=%.2fGiB opt_state=%.2fGiB "
        "other=%.2fGiB allocated=%.2fGiB peak=%.2fGiB",
        tag,
        params / GIB,
        grads / GIB,
        opt_state / GIB,
        (allocated - known) / GIB,
        allocated / GIB,
        api.max_memory_allocated() / GIB,
    )
