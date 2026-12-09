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

A dry run keeps compute real (kernels, allocator, weights, data) and replaces
the collectives with local no-ops, so a recipe can be exercised on one card
without a real collective fabric.

The block has one field, ``rank_id``, and the block's presence is the switch:

* No block means a real run: every rank trains with the backend the recipe
  names.
* ``--dry_run.rank_id=3`` appended to the real command, or ``rank_id: 3`` in the
  recipe, turns the launch into a simulation. The process the launcher started
  as rank 3 runs the real rank-3 code path with fake collectives; every other
  process of the launch exits before a process group is built, so the simulation
  occupies one card.

A block without a rank is rejected when it is built, so no half-enabled block
exists to be carried around; the rest of the tree may rely on ``rank_id`` being
a non-negative integer.

The topology is never configured here. ``WORLD_SIZE`` comes from the launcher
(``torchrun --nnodes=M --nproc-per-node=N`` writes ``M*N``), exactly as in a real
run, and ``rank_id`` must name a rank inside that world. Setting ``rank_id``
also upgrades the recipe's real backend (``hccl`` / ``nccl`` / ``gloo``) to the
fake one in place; see ``TrainerConfig.__post_init__``.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class DryRunConfig:
    """Simulation settings for one dry-run process.

    Args:
        rank_id: The global rank this launch simulates. The block only exists in
            an enabled run, so the value is required: the process whose launcher
            rank equals it trains, and the rest exit before building a process
            group. It must lie inside ``WORLD_SIZE``.
    """

    rank_id: Optional[int] = None

    def __post_init__(self) -> None:
        """Reject a block that does not name a rank of the launch.

        Raises:
            ValueError: ``rank_id`` is missing, is not an integer, or is
                negative.
        """
        if self.rank_id is None:
            raise ValueError(
                "dry_run.rank_id is what enables the simulation: it names the "
                "one global rank this launch simulates, and every other process "
                "of the same launch exits. Set it (for example "
                "--dry_run.rank_id=0) to simulate, or remove the dry_run block "
                "to run for real."
            )
        if isinstance(self.rank_id, bool) or not isinstance(self.rank_id, int):
            raise ValueError(
                "dry_run.rank_id must be an integer, got "
                f"{self.rank_id!r}. The block names one global rank of the "
                "launch, for example --dry_run.rank_id=0."
            )
        if self.rank_id < 0:
            raise ValueError(
                f"dry_run.rank_id must be non-negative, got {self.rank_id!r}."
            )
