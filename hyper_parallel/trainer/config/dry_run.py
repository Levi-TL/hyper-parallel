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

The block has three fields and its presence is the switch::

    dry_run:
      level: 1            # 0 = fake collectives + fake compute, 1 = fake collectives + real compute
      rank_id: 3          # global rank this process stands for
      world_size: 8192    # rank count of the world being simulated

* No block means a real run.
* ``level: 0`` selects the FakeTensor logical-memory dry run (fake collectives
  and fake compute), the original ``hyper_parallel.tools.dryrun`` flow.
* ``level: 1`` selects the single-process fake-PG dry run (fake collectives and
  real compute): one process builds a process group for the declared world and
  runs the real code path of ``rank_id`` on one accelerator.
* ``rank_id`` is the global rank this process stands for; it must be a
  non-negative integer strictly inside ``world_size``.
* ``world_size`` is the rank count of the simulated world. It is always
  required: a plain ``python -m ...`` launch writes no ``WORLD_SIZE``, so the
  world cannot be inferred from the environment.

A dry run always upgrades the recipe's real backend (``hccl`` / ``nccl`` /
``gloo``) to the fake one; writing ``training.backend='fake'`` without a
``dry_run`` block is rejected.
"""

from dataclasses import dataclass
from typing import Optional

#: Fake collectives + fake compute (FakeTensor logical memory dry run).
LEVEL_FAKE_COMM_FAKE_COMPUTE = 0

#: Fake collectives + real compute (single-process fake process group).
LEVEL_FAKE_COMM_REAL_COMPUTE = 1

SUPPORTED_LEVELS = (LEVEL_FAKE_COMM_FAKE_COMPUTE, LEVEL_FAKE_COMM_REAL_COMPUTE)


@dataclass
class DryRunConfig:
    """Simulation settings for one dry-run process.

    Args:
        level: Simulation level. ``0`` runs fake collectives with fake compute
            (the FakeTensor logical-memory runner); ``1`` runs fake collectives
            with real compute. Defaults to ``1``.
        rank_id: Global rank this process stands for. Required, non-negative
            integer inside ``world_size``.
        world_size: Rank count of the simulated world. Required positive
            integer.
    """

    level: Optional[int] = LEVEL_FAKE_COMM_REAL_COMPUTE
    rank_id: Optional[int] = None
    world_size: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate the block and the simulated identity it names.

        Raises:
            ValueError: A field is missing, has the wrong type, names an
                unsupported level, or ``rank_id`` lies outside ``world_size``.
        """
        if isinstance(self.level, bool) or not isinstance(self.level, int):
            raise ValueError(
                "dry_run.level must be an integer (0 = fake collectives + fake "
                f"compute, 1 = fake collectives + real compute), got {self.level!r}."
            )
        if self.level not in SUPPORTED_LEVELS:
            raise ValueError(
                f"dry_run.level must be one of {SUPPORTED_LEVELS}, got {self.level!r}."
            )

        if self.rank_id is None:
            raise ValueError(
                "dry_run.rank_id is required: it names the one global rank this "
                "launch simulates. Set it (for example --dry_run.rank_id=0), or "
                "remove the dry_run block to run for real."
            )
        if isinstance(self.rank_id, bool) or not isinstance(self.rank_id, int):
            raise ValueError(
                "dry_run.rank_id must be an integer, got "
                f"{self.rank_id!r}. The block names one global rank of the "
                "simulated world, for example --dry_run.rank_id=0."
            )
        if self.rank_id < 0:
            raise ValueError(
                f"dry_run.rank_id must be non-negative, got {self.rank_id!r}."
            )

        if self.world_size is None:
            raise ValueError(
                "dry_run.world_size is required: it is the rank count of the "
                "simulated world (for example --dry_run.world_size=8192). A "
                "plain python -m launch writes no WORLD_SIZE, so the world must "
                "be declared in the block."
            )
        if isinstance(self.world_size, bool) or not isinstance(self.world_size, int):
            raise ValueError(
                "dry_run.world_size must be an integer, got "
                f"{self.world_size!r}. It is the rank count of the world being "
                "simulated, for example --dry_run.world_size=8192."
            )
        if self.world_size < 1:
            raise ValueError(
                "dry_run.world_size must be at least 1, got "
                f"{self.world_size!r}."
            )
        if self.rank_id >= self.world_size:
            raise ValueError(
                f"dry_run.rank_id={self.rank_id} must be inside the simulated "
                f"world of size {self.world_size}."
            )

    @property
    def is_level_zero(self) -> bool:
        """Whether this block selects the fake-compute (FakeTensor) level."""
        return self.level == LEVEL_FAKE_COMM_FAKE_COMPUTE

    @property
    def is_level_one(self) -> bool:
        """Whether this block selects the real-compute (fake PG) level."""
        return self.level == LEVEL_FAKE_COMM_REAL_COMPUTE
