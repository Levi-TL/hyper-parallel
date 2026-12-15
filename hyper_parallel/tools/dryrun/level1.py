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
"""Dry-run runner: one simulated rank, selected by ``dry_run.level``.

The unified configuration block (issue #2007) has three fields: ``level``,
``rank_id`` and ``world_size``. Both levels run from one process started with
``python -m <entry> <recipe>`` and never from a multi-process ``torchrun``
launch:

* ``level: 0`` (fake collectives + fake compute) dispatches to the original
  FakeTensor logical-memory runner, :class:`HyperModelsDryRunRunner`.
* ``level: 1`` (fake collectives + real compute) builds a process group for the
  declared world inside this process and runs the real rank-``rank_id`` code
  path on the fake backend. Compute, allocator, weights and data stay real;
  collectives are local no-ops. No peers are needed and one card is used.

For level 1 the process adopts the identity the launcher would have given it:
``RANK``, ``WORLD_SIZE`` and ``LOCAL_RANK`` are written from the configuration
before anything else runs, so every consumer of those variables --- log gating,
sidecar startup, data preparation, the process group itself, torch's node-local
rank lookup --- sees the rank being simulated instead of the physical process.
"""

import logging
import os
from pathlib import Path
from typing import Any, Optional, Sequence

from hyper_parallel.trainer.config.dry_run import (
    DryRunConfig,
    LEVEL_FAKE_COMM_FAKE_COMPUTE,
)

logger = logging.getLogger(__name__)


def run_dry_run(config: Any, overrides: Sequence[str] = ()) -> None:
    """Run one simulated rank according to ``config.dry_run.level``.

    Args:
        config: Resolved ``TrainerConfig`` whose ``dry_run`` block is set. For
            level 1 it carries ``rank_id`` and ``world_size`` and the block
            already selected ``training.backend="fake"`` at configuration time.
        overrides: Remaining CLI overrides, forwarded to the codegen sidecar
            exactly as ``scripts/train_lm.py`` does.

    Raises:
        ValueError: The launch started more than one process.
    """
    dry_run = getattr(config, "dry_run", None)
    if not isinstance(dry_run, DryRunConfig):
        raise ValueError(
            "run_dry_run requires a resolved dry_run block (level, rank_id and "
            "world_size)"
        )
    if dry_run.level == LEVEL_FAKE_COMM_FAKE_COMPUTE:
        _run_level_zero(config, dry_run)
        return

    rank_id = dry_run.rank_id
    _refuse_multi_process_launch()
    _adopt_identity(rank_id, dry_run.world_size)
    _scope_checkpoint_dir(config, rank_id)
    _start_codegen_sidecar(config, overrides)

    # Imported late: the trainer pulls in the whole parallel stack.
    from hyper_parallel.trainer.text_trainer import TextTrainer  # pylint: disable=C0415

    TextTrainer(config).train()


def _run_level_zero(config: Any, dry_run: DryRunConfig) -> None:
    """Run the original FakeTensor dry run (fake collectives + fake compute).

    The level-0 runner predates the unified single-process identity handshake
    and normally receives its rank from ``torchrun``. It already builds its
    own fake process group from the explicit :class:`DryRunRuntime`, so the
    unified single-process launch only has to translate the block and hand that
    runtime in; its own data adapter and logical-memory tracker stay untouched.
    """
    _refuse_multi_process_launch()
    _adopt_identity(dry_run.rank_id, dry_run.world_size)

    # Imported late: these pull in torch and the FakeTensor patch stack.
    from hyper_parallel.tools.dryrun.config import (  # pylint: disable=C0415
        DryRunConfig as LevelZeroDryRunConfig,
        DryRunSnapshotConfig,
    )
    from hyper_parallel.tools.dryrun.runner import (  # pylint: disable=C0415
        HyperModelsDryRunRunner,
    )
    from hyper_parallel.tools.dryrun.runtime import DryRunRuntime  # pylint: disable=C0415

    level_zero_config = LevelZeroDryRunConfig(
        ranks=[dry_run.rank_id],
        snapshot=DryRunSnapshotConfig(),
    )
    runtime = DryRunRuntime(
        rank=dry_run.rank_id,
        world_size=dry_run.world_size,
        local_rank=0,
    )
    original_dry_run = config.dry_run
    config.dry_run = level_zero_config
    try:
        HyperModelsDryRunRunner(config, runtime).run()
    finally:
        config.dry_run = original_dry_run


def _refuse_multi_process_launch() -> None:
    """Refuse to run as one process of a launch that laid out several.

    A simulation builds the whole world inside one process, so the other
    processes of such a launch have nothing to do --- but nothing would stop
    them either. Each one would adopt the same simulated rank and run the same
    training step: they are not peers of each other (the fake backend has no
    peers), they are N identical copies. They would occupy N devices, do N
    times the work for one result, and write the same ``rank_{n}`` checkpoint
    files from N processes at once.

    The launcher is recognised by ``RANK``, not by ``WORLD_SIZE``: torchrun
    writes both, while a plain launch may set ``WORLD_SIZE`` alone to declare
    the world it simulates, and the configuration reads that as a declaration
    rather than as a process count.

    Checked before the identity is adopted, while the variables still describe
    the real launch.

    Raises:
        ValueError: The launcher laid out more than one process, or wrote a
            ``WORLD_SIZE`` that is not an integer.
    """
    if os.environ.get("RANK") is None:
        # No launcher: nothing laid out a process list. A ``WORLD_SIZE`` here is
        # a hand-written declaration of the simulated world, if anything.
        return
    raw_world = os.environ.get("WORLD_SIZE")
    if raw_world is None:
        return
    try:
        world_size = int(raw_world)
    except ValueError as exc:
        raise ValueError(
            f"WORLD_SIZE={raw_world!r} written by the launcher is not an "
            "integer, so the process count of this launch is unknown."
        ) from exc
    if world_size <= 1:
        return
    raise ValueError(
        f"this launch started {world_size} processes, but a dry run is one "
        "process: it builds a process group for the whole simulated world by "
        "itself and needs no peers. Start it with python instead of torchrun."
    )


def _adopt_identity(rank_id: int, world_size: Optional[int]) -> None:
    """Write the simulated identity into the launcher variables.

    Code throughout the tree reads ``RANK``, ``WORLD_SIZE`` and ``LOCAL_RANK``
    directly. Rather than making each of them aware of the dry-run block, the
    launch writes the identity the block describes once, here, so every reader
    keeps working unchanged and all of them agree on which rank is running.

    ``LOCAL_RANK`` is the device index, not the simulated rank: a dry run
    occupies exactly one card and is the only process on its node, so its
    local index is 0. Leaving it unset is not an option --- torchrun is the
    only thing that writes it, and ``torch.distributed.get_node_local_rank()``
    raises ``RuntimeError: LOCAL_RANK is not in the environment`` rather than
    defaulting, which aborted the trainer before the first step. A run that
    wants a different card moves it into view with
    ``ASCEND_RT_VISIBLE_DEVICES`` / ``CUDA_VISIBLE_DEVICES``, so that it is
    device 0 of this process.

    Args:
        rank_id: Global rank this process stands for.
        world_size: Rank count of the world being simulated, or ``None`` when
            the configuration did not resolve one (it refuses that before a
            launch starts, so this only guards direct calls).
    """
    os.environ["RANK"] = str(rank_id)
    if world_size is not None:
        os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = "0"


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
    # Codegen is only needed by runs that were configured with a YAML recipe.
    from hyper_parallel.codegen.train_sidecar import start_codegen_sidecar  # pylint: disable=C0415

    start_codegen_sidecar(yaml_path, list(overrides))


__all__ = ["run_dry_run"]
