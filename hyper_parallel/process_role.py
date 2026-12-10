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
"""Process-role questions for a dry run.

Naming rule: ``dry run`` names the simulated launch (``dry_run.rank_id`` in the
configuration, :func:`is_dry_run` here); ``fake`` names only the torch
distributed backend that such a launch runs on. The two cannot drift apart
because the configuration rejects ``training.backend='fake'`` without a
``dry_run`` block.

A dry run is one process that stands for the whole topology: it adopts the
identity its block declares (``rank_id`` and ``world_size``), builds the process
group for that world by itself, and runs the real code path of that rank on the
``fake`` backend. Two questions come up in that code path:

* :func:`is_dry_run` - "are the collectives no-ops?". Code that would otherwise
  wait for data a no-op never delivers (a batch broadcast, an object gather that
  returns this rank's own input in every slot, an all-to-all that never writes
  its output) asks this and takes the dry-run branch. Real runs pay one
  ``dist.get_backend()`` read per call.
* :func:`is_main_process` - "should this process do the work global rank 0 does
  for every rank?". A rank-0 duty whose *product is input to the other ranks*
  (build the shared dataset cache, download the shared index file, write the
  checkpoint metadata) has to be done by the simulated rank too, or its own path
  cannot complete. Rank-0 duties nobody else reads are left alone: the simulated
  rank skips them exactly as the real rank N does.

:func:`is_dry_run` reads the live default process group instead of caching a
process-wide flag on purpose. A group created outside
``initialize_distributed`` (that function returns early when a group already
exists, and unit tests create one directly) never passes a single place where
such a flag could be set; the trainer teardown destroys the group and the
async-checkpoint child replaces it with a ``gloo`` one, which would leave a
flag stale. A read costs about a microsecond, and only the expert-parallel
exchange asks per step (``EPContext`` keeps the answer per instance).

This module lives at the package root on purpose. The question is asked at
import time by both ``hyper_parallel.data`` and ``hyper_parallel.trainer``, and
``hyper_parallel.distributed`` pulls in the whole sharding subsystem (whose
``encoder_parallel`` imports ``hyper_parallel.data`` back), so hosting it there
would create an import cycle. It depends on nothing but torch.
"""

import torch.distributed as dist

__all__ = ["is_dry_run", "is_main_process"]


def is_dry_run() -> bool:
    """Report whether this process is a dry run (collectives are local no-ops).

    Returns:
        True when the default process group exists and runs the fake backend.
    """
    if not dist.is_initialized():
        return False
    return str(dist.get_backend()).lower() == "fake"


def is_main_process() -> bool:
    """Report whether this process must do the work global rank 0 does for all.

    True when distributed is not initialized, when this is global rank 0, or
    when this is a dry run. The dry-run case is unconditional on purpose: a
    dry run has exactly one training process, and where the real code waits for
    rank 0's product, that process has to produce it itself.

    Returns:
        bool: True if this process should perform rank 0's shared duties.
    """
    if is_dry_run():
        return True
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0
