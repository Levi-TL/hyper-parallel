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
"""Dry-run runner: one simulated rank, real compute, fake collectives.

The launch is the real one (``torchrun ... <entry> recipe.yaml``) plus one
argument, ``--dry_run.rank_id=N``. The launcher still starts every process of
the topology, so ``WORLD_SIZE`` is the real world size, but only the process
that the launcher started as rank ``N`` trains: it runs the real rank-``N`` code
path with the fake backend (compute, allocator, weights and data stay real;
collectives are local no-ops). Every other process returns from
:func:`run_dry_run` before a process group exists or a device is touched, so a
simulation costs one card.

This module does not build a trainer and does not replace the training loop.
It owns two decisions a real run never makes:

* which process of the launch trains (``RANK == dry_run.rank_id``);
* where the checkpoint goes, so that simulations of different ranks, started
  against the same recipe, do not write into one directory.
"""

import logging
import os
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)


def run_dry_run(config: Any, overrides: Sequence[str] = ()) -> None:
    """Run one simulated rank with real compute.

    Args:
        config: Resolved ``TrainerConfig`` whose ``dry_run`` block is set and
            carries a ``rank_id``. The block already selected
            ``training.backend="fake"`` at configuration time.
        overrides: Remaining CLI overrides, forwarded to the codegen sidecar
            exactly as ``scripts/train_lm.py`` does.

    Raises:
        ValueError: ``config.dry_run`` is missing, or its ``rank_id`` lies
            outside the world the launcher created.
    """
    dry_run = getattr(config, "dry_run", None)
    if dry_run is None:
        raise ValueError(
            "run_dry_run requires a dry_run configuration block; add "
            "--dry_run.rank_id=<rank> to the command line."
        )

    launcher_rank = int(os.environ.get("RANK", "0"))
    launcher_world_size = int(os.environ.get("WORLD_SIZE", "1"))

    _check_target_rank(dry_run.rank_id, launcher_world_size)
    if launcher_rank != dry_run.rank_id:
        # Return before anything observable happens: no process group, no
        # device selected, no directory created.
        logger.info(
            "dry_run.rank_id=%s: this process is rank %s of %s and has nothing "
            "to do; the matching process simulates the run. Exiting before "
            "building a process group or touching a device.",
            dry_run.rank_id,
            launcher_rank,
            launcher_world_size,
        )
        return

    _scope_checkpoint_dir(config, launcher_rank)
    _start_codegen_sidecar(config, overrides)

    # Imported late: the trainer pulls in the whole parallel stack.
    from hyper_parallel.trainer.text_trainer import TextTrainer

    TextTrainer(config).train()


def _check_target_rank(rank_id: Optional[int], world_size: int) -> None:
    """Reject a target rank that no process in this launch can stand for.

    Without this, an out-of-range ``rank_id`` is silent: every process finds
    itself not matching, exits cleanly, and the run reports success having done
    nothing.

    Args:
        rank_id: The configured target rank. ``None`` cannot reach here (the
            configuration rejects a block without one), but is tolerated.
        world_size: Rank count the launcher laid out.

    Raises:
        ValueError: ``rank_id`` is outside ``[0, world_size)``.
    """
    if rank_id is None:
        return
    if not 0 <= rank_id < world_size:
        raise ValueError(
            f"dry_run.rank_id={rank_id} is outside the world of size "
            f"{world_size} this launch created. Launch the topology the "
            "simulation should run in (torchrun --nnodes/--nproc-per-node) or "
            f"pick a rank below {world_size}."
        )


def _scope_checkpoint_dir(config: Any, rank: int) -> None:
    """Append ``rank_{n}`` to ``checkpoint.checkpoint_dir``, idempotently.

    Every other artifact follows the recipe exactly as in a real run. Only the
    checkpoint directory is given a per-rank level: simulations of different
    ranks are separate launches started against the same recipe, and DCP names
    its files ``<...>_rank<N>_...`` inside step directories shared by all ranks
    of one run.
    """
    checkpoint = getattr(config, "checkpoint", None)
    if checkpoint is None:
        return
    value = getattr(checkpoint, "checkpoint_dir", None)
    if not value:
        return
    path = Path(str(value))
    if path.name == f"rank_{rank}":
        return
    checkpoint.checkpoint_dir = str(path / f"rank_{rank}")


def _start_codegen_sidecar(config: Any, overrides: Sequence[str]) -> None:
    """Start the codegen sidecar exactly like ``scripts/train_lm.py``."""
    yaml_path = getattr(config, "_yaml_path", None)
    if not yaml_path:
        return
    from hyper_parallel.codegen.train_sidecar import start_codegen_sidecar

    start_codegen_sidecar(yaml_path, list(overrides))
