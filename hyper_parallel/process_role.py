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

A dry run is launched exactly like a real one; only the process the launcher
started as rank ``dry_run.rank_id`` trains, with the ``fake`` backend. That
process runs the real code path of its rank. Two questions come up in the real
code path and are answered here:

* ``is_fake_backend_active`` - "are the collectives no-ops?". Code that would
  otherwise wait for data that a no-op never delivers (a batch broadcast, an
  object gather that returns this rank's own input in every slot, an all-to-all
  that never writes its output) checks this and takes the dry-run branch.
* ``is_main_process`` - "should this process do the work global rank 0 does for
  every rank?". A rank-0 duty whose *product is input to the other ranks*
  (build the shared dataset cache, download the shared index file, write the
  checkpoint metadata) has to be done by the simulated rank too, or its own
  path cannot complete. Rank-0 duties whose product nobody else reads (write
  the config, print the rank-0 log lines) are left alone: the simulated rank
  skips them exactly as the real rank N does.

This module lives at the package root on purpose. The question is asked at
import time by both ``hyper_parallel.data`` and ``hyper_parallel.trainer``, and
``hyper_parallel.distributed`` pulls in the whole sharding subsystem (whose
``encoder_parallel`` imports ``hyper_parallel.data`` back), so hosting it there
would create an import cycle. It depends on nothing but torch.
"""

__all__ = ["is_fake_backend_active", "is_fake_comm", "is_main_process"]


def is_fake_backend_active() -> bool:
    """Report whether the default process group runs the fake backend.

    Returns:
        True when the default PG exists and is the fake backend.
    """
    try:
        import torch.distributed as dist
    except ImportError:
        return False

    if not dist.is_initialized():
        return False
    try:
        return str(dist.get_backend()).lower() == "fake"
    except (RuntimeError, ValueError):
        # Some torch builds raise when the default group is not a real PG.
        return False


def is_fake_comm() -> bool:
    """Report whether collectives are simulated (the fake backend is bound).

    Returns:
        True when the default PG exists and is the fake backend.
    """
    return is_fake_backend_active()


def is_main_process() -> bool:
    """Report whether this process must do the work global rank 0 does for all.

    True when distributed is not initialized, when this is global rank 0, or
    when the fake backend is active. The fake case is unconditional on purpose:
    a dry run has exactly one training process, and where the real code waits
    for rank 0's product, that process has to produce it itself.

    Returns:
        bool: True if this process should perform rank 0's shared duties.
    """
    if is_fake_backend_active():
        return True

    try:
        import torch.distributed as dist
    except ImportError:
        return True

    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0
