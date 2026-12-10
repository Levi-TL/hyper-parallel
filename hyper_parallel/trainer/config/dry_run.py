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

The block has two fields, ``rank_id`` and ``world_size``, and the block's
presence is the switch:

* No block means a real run: every rank trains with the backend the recipe
  names.
* ``--dry_run.rank_id=3`` appended to the real command, or ``rank_id: 3`` in the
  recipe, turns the launch into a simulation.

``rank_id`` names the global rank to simulate and is always required. The world
that rank belongs to comes from one of two places, checked in this order:

1. ``world_size`` in the block, when the recipe declares the topology;
2. ``WORLD_SIZE`` written by the launcher
   (``torchrun --nnodes=M --nproc-per-node=N`` writes ``M*N``), when the launch
   itself lays the topology out.

A plain ``python -m ...`` launch writes no ``WORLD_SIZE``, so a single-process
simulation of a larger world must declare ``world_size``. Missing it is
rejected at configuration time rather than silently describing a one-rank
world. A declared value wins over the launcher's, so one process can stand for
a world larger than the one the launcher laid out; ``rank_id`` must lie inside
the world that was resolved here.

A block without a rank is rejected when it is built, so no half-enabled block
exists to be carried around; the rest of the tree may rely on ``rank_id`` being
a non-negative integer and on ``world_size`` being either ``None`` (nothing
declared, no launcher) or a positive integer.

Setting ``rank_id`` also upgrades the recipe's real backend (``hccl`` /
``nccl`` / ``gloo``) to the fake one in place; see
``TrainerConfig.__post_init__``.
"""

import os
from dataclasses import dataclass
from typing import Optional


def launcher_world_size() -> Optional[int]:
    """Return ``WORLD_SIZE`` written by the launcher, or ``None`` when absent.

    Returns:
        The rank count the launcher laid out, or ``None`` for a plain
        ``python -m ...`` launch, which writes no launcher variables.

    Raises:
        ValueError: The variable exists but is not an integer.
    """
    raw = os.environ.get("WORLD_SIZE")
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"WORLD_SIZE={raw!r} written by the launcher is not an integer. "
            "It is the rank count the launcher laid out, and a dry run reads it "
            "when dry_run.world_size is not set."
        ) from exc


@dataclass
class DryRunConfig:
    """Simulation settings for one dry-run process.

    Args:
        rank_id: The global rank this launch simulates. The block only exists in
            an enabled run, so the value is required. It must lie inside the
            resolved ``world_size``.
        world_size: Rank count of the world being simulated. Optional: when
            omitted, the launcher's ``WORLD_SIZE`` is used. Required when no
            launcher supplies one, which is the case for a plain
            ``python -m ...`` launch.
    """

    rank_id: Optional[int] = None
    world_size: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate the block and resolve the world it belongs to.

        Raises:
            ValueError: ``rank_id`` is missing, is not an integer, or is
                negative; or ``world_size`` is not a positive integer, or the
                launcher's value cannot be read as one.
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

        if self.world_size is None:
            # A declared world is what a single-process simulation uses; a
            # launch that laid a topology out already wrote the same number to
            # the environment, and reusing it keeps one source per launch.
            self.world_size = launcher_world_size()
        if self.world_size is None:
            return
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
