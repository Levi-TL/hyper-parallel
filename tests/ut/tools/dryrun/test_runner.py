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
"""Dry-run runner contract (no torch required for the cases below).

The runner makes two decisions a real run never makes: which process of the
launch trains, and where its checkpoint goes. These cases pin both without
building a trainer.
"""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hyper_parallel.tools.dryrun.runner import (
    _check_target_rank,
    _scope_checkpoint_dir,
    run_dry_run,
)

_SAVED_ENV_KEYS = ("RANK", "WORLD_SIZE")


def _config(dry_run, checkpoint_dir=None):
    return SimpleNamespace(
        dry_run=dry_run,
        checkpoint=SimpleNamespace(checkpoint_dir=checkpoint_dir),
    )


class _EnvMixin:
    def setUp(self):
        self._saved = {key: os.environ.get(key) for key in _SAVED_ENV_KEYS}

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class TestTargetRankGuard(unittest.TestCase):
    def test_out_of_range_rank_fails_instead_of_running_nothing(self):
        # Every process would find itself not matching, exit cleanly, and the
        # launch would report success having done nothing.
        with self.assertRaises(ValueError) as ctx:
            _check_target_rank(8, 8)
        self.assertIn("rank_id=8", str(ctx.exception))

    def test_a_rank_inside_the_world_is_accepted(self):
        _check_target_rank(0, 1)
        _check_target_rank(7, 8)

    def test_unset_rank_cannot_reach_the_guard(self):
        _check_target_rank(None, 8)


class TestCheckpointDirScoping(unittest.TestCase):
    def test_appends_the_rank_once(self):
        config = _config(SimpleNamespace(rank_id=3), checkpoint_dir="/out/ckpt")
        _scope_checkpoint_dir(config, 3)
        self.assertEqual(config.checkpoint.checkpoint_dir, str(Path("/out/ckpt") / "rank_3"))
        _scope_checkpoint_dir(config, 3)
        self.assertEqual(config.checkpoint.checkpoint_dir, str(Path("/out/ckpt") / "rank_3"))

    def test_leaves_empty_and_missing_values_alone(self):
        config = _config(SimpleNamespace(rank_id=3))
        _scope_checkpoint_dir(config, 3)
        self.assertIsNone(config.checkpoint.checkpoint_dir)
        _scope_checkpoint_dir(SimpleNamespace(dry_run=SimpleNamespace(rank_id=3)), 3)

    def test_scoping_is_applied_in_place(self):
        # The trainer reads the attribute later; returning a new path without
        # mutating the config would scope nothing.
        config = _config(SimpleNamespace(rank_id=2), checkpoint_dir="/out/ckpt")
        _scope_checkpoint_dir(config, 2)
        self.assertTrue(config.checkpoint.checkpoint_dir.endswith("rank_2"))


class TestProcessSelection(_EnvMixin, unittest.TestCase):
    def test_other_ranks_exit_before_anything_is_built(self):
        os.environ["RANK"] = "5"
        os.environ["WORLD_SIZE"] = "8"
        config = _config(SimpleNamespace(rank_id=3), checkpoint_dir="/out/ckpt")
        with patch("hyper_parallel.tools.dryrun.runner._start_codegen_sidecar") as sidecar:
            run_dry_run(config)
        sidecar.assert_not_called()
        self.assertEqual(config.checkpoint.checkpoint_dir, "/out/ckpt")

    def test_missing_block_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            run_dry_run(SimpleNamespace(dry_run=None))
        self.assertIn("--dry_run.rank_id", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
