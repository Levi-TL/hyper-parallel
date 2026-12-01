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
"""Dry-run (simulation) configuration block.

A dry run replaces the collectives with local no-ops while keeping compute
real, so one process can stand for one logical rank of a much larger world.
The block is deliberately separate from ``training``: ``training.backend``
answers "which collective implementation runs", this block answers "which
rank of which world is this process pretending to be" --- and the second
question has no analogue in a real run.

Two quantities have two sources each, and the precedence is the whole point:

* ``world_size`` --- taken from the configuration when set, otherwise from
  ``WORLD_SIZE``. A full-topology run (``torchrun --nproc_per_node=N``) never
  writes it, so the value is the launcher's, exactly like a real run. Only a
  run whose *process count differs from the simulated world* (one card
  standing for rank 3 of 8096) needs the explicit value, because nothing in
  the environment can infer 8096 from a single process.
* ``rank_id`` --- taken from the configuration when set, otherwise from
  ``RANK``. Left unset under ``torchrun --nproc_per_node=N``, the N processes
  take ranks 0..N-1 just like a real run.

Both fallbacks are what keep "same YAML, same launch command as a real run"
true; the explicit values are the escape hatch, not the default path.
"""

from dataclasses import dataclass, field
from typing import Literal, Optional

#: Fake collectives + fake compute. Reserved: the operator-level dry-run
#: runner that implements it is not part of this branch yet, so selecting it
#: fails fast at configuration time instead of silently running level 1.
LEVEL_FAKE_COMM_FAKE_COMPUTE = 0

#: Fake collectives + real compute. This is the implemented level.
LEVEL_FAKE_COMM_REAL_COMPUTE = 1

#: Levels this branch can actually execute.
IMPLEMENTED_LEVELS = (LEVEL_FAKE_COMM_REAL_COMPUTE,)

#: Default guard for one collective's request size. ``None`` derives the
#: threshold from the device memory instead of using a fixed byte count.
DEFAULT_MAX_COLLECTIVE_BYTES: Optional[int] = None


@dataclass
class DryRunSnapshotConfig:
    """Where a dry run writes its memory evidence.

    Args:
        path: Directory for snapshot artifacts. ``None`` keeps everything in
            memory and writes nothing.
        stack_depth: Allocator stack depth captured per block; ``0`` disables
            stack collection.
    """

    path: Optional[str] = "outputs/dry_run"
    stack_depth: int = 64

    def __post_init__(self) -> None:
        """Reject a stack depth outside the documented range."""
        if not 0 <= self.stack_depth <= 256:
            raise ValueError(
                f"dry_run.snapshot.stack_depth must be within [0, 256], "
                f"got {self.stack_depth!r}."
            )


@dataclass
class DryRunConfig:
    """Simulation settings for one dry-run process.

    Args:
        level: Simulation fidelity. ``1`` (fake collectives + real compute) is
            the implemented level; ``0`` is reserved and rejected until its
            runner lands.
        rank_id: Global rank this process stands for. ``None`` follows
            ``RANK``, which is what a ``torchrun --nproc_per_node=N`` launch
            needs; set it to pin a single process to one rank of a larger
            world.
        world_size: Rank count the *real* run of this recipe would use. ``None``
            follows ``WORLD_SIZE``. Only needed when the process count differs
            from the simulated world.
        target_device: Device type the run pretends to use. It selects the
            device a fake process group must be bound to, and it is what the
            logical-memory accounting reports against.
        max_collective_bytes: Fail-fast threshold for one collective's request
            size (``group_size x tensor bytes``). ``None`` derives it from the
            device memory. A request above it almost always means a gather on
            an already-replicated tensor, which explodes as ``world_size``
            grows instead of staying constant.
        snapshot: Memory evidence destination.
    """

    level: int = LEVEL_FAKE_COMM_REAL_COMPUTE
    rank_id: Optional[int] = None
    world_size: Optional[int] = None
    target_device: Literal["npu", "cuda"] = "npu"
    max_collective_bytes: Optional[int] = DEFAULT_MAX_COLLECTIVE_BYTES
    snapshot: DryRunSnapshotConfig = field(default_factory=DryRunSnapshotConfig)

    def __post_init__(self) -> None:
        """Reject levels this branch cannot run and impossible identities.

        The ``level`` check is intentionally at the configuration boundary:
        a user who selects level 0 must learn immediately that the branch has
        no runner for it, not after the model has been built and the first
        collective silently behaved like level 1.
        """
        if self.level == LEVEL_FAKE_COMM_FAKE_COMPUTE:
            raise ValueError(
                "dry_run.level=0 (fake collectives + fake compute) is not "
                "implemented in this branch; only level=1 (fake collectives + "
                "real compute) runs here. Level 0 arrives with the "
                "operator-level dry-run runner, which also brings its own "
                "FakeTensor kernels."
            )
        if self.level != LEVEL_FAKE_COMM_REAL_COMPUTE:
            raise ValueError(
                f"dry_run.level must be one of "
                f"{list(IMPLEMENTED_LEVELS)} in this branch, got {self.level!r}."
            )
        if self.rank_id is not None and self.rank_id < 0:
            raise ValueError(
                f"dry_run.rank_id must be non-negative, got {self.rank_id!r}."
            )
        if self.world_size is not None and self.world_size <= 0:
            raise ValueError(
                f"dry_run.world_size must be positive, got {self.world_size!r}."
            )
        if (
            self.rank_id is not None
            and self.world_size is not None
            and self.rank_id >= self.world_size
        ):
            raise ValueError(
                f"dry_run.rank_id={self.rank_id} is outside the declared world "
                f"of size {self.world_size}. A rank outside the world has no "
                "shard, mesh coordinate or checkpoint offset, so it cannot be "
                "simulated."
            )
        if self.max_collective_bytes is not None and self.max_collective_bytes <= 0:
            raise ValueError(
                "dry_run.max_collective_bytes must be positive when set, "
                f"got {self.max_collective_bytes!r}."
            )
