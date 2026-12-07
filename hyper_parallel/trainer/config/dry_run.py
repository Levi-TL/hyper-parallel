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

The block has one field, ``rank_id``, and that field is the switch:

* Not set (``None``) means the launch is a real run: every rank trains with the
  backend the recipe names.
* Set - ``--dry_run.rank_id=3`` appended to the real command, or ``rank_id: 3``
  in the recipe - turns the launch into a simulation. The process the launcher
  started as rank 3 runs the real rank-3 code path with fake collectives; every
  other process of the launch exits before a process group is built, so the
  simulation occupies one card.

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
        rank_id: The global rank this launch simulates. ``None`` means "not
            enabled" (a real run). Otherwise the process whose launcher rank
            equals this value trains; the rest exit before building a process
            group. It must lie inside ``WORLD_SIZE``.
    """

    rank_id: Optional[int] = None

    def __post_init__(self) -> None:
        """Reject a rank that cannot name a process of any launch."""
        if self.rank_id is not None and self.rank_id < 0:
            raise ValueError(
                f"dry_run.rank_id must be non-negative, got {self.rank_id!r}."
            )
