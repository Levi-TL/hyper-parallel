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
"""Dry-run (simulation) runner.

One command, one added argument::

    torchrun --nnodes=32 --nproc-per-node=8 -m scripts.train_lm recipe.yaml \
        --dry_run.rank_id=32

That is the real launch with one argument appended. The training entry points
(``scripts/train_lm.py`` and the examples) hand a resolved ``dry_run`` block to
:func:`run_dry_run`, which lets the one process whose launcher rank equals
``rank_id`` train with fake collectives and real compute; every other process of
the launch exits before a process group is built.

The package assembles, it does not re-implement training: process-group
construction, mesh and shard layout, the trainer loop, callbacks and the
optimizer are the real ones.
"""

from hyper_parallel.tools.dryrun.runner import run_dry_run

__all__ = ["run_dry_run"]
