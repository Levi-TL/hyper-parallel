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
"""Dry-run (simulation) entry points.

One command, one configuration block, one level switch::

    torchrun --nproc_per_node=1 -m hyper_parallel.tools.dryrun recipe.yaml

with ``dry_run.level`` selecting the fidelity. Level 1 (fake collectives, real
compute) is implemented here. Level 0 (fake collectives *and* fake compute)
needs the operator-level runner and its FakeTensor kernels; it is deliberately
absent rather than half-implemented, so selecting it fails at configuration
time instead of quietly behaving like level 1.

What is shared by both levels is everything that is not "does a kernel run":
the process-group construction, the mesh and shard layout, the trainer loop,
callbacks, the optimizer, and the artifact/metadata conventions. That is why
this package stays thin - it assembles, it does not re-implement training.
"""

from hyper_parallel.tools.dryrun.level1 import run_level1

__all__ = ["run_level1"]
