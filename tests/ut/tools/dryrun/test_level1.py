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
"""Single-process dry-run runner contract for both levels (issue #2007).

``level: 1`` adopts the simulated identity, scopes the checkpoint directory
and runs the real trainer on the fake backend. ``level: 0`` bridges the same
unified block to the original FakeTensor runner.
"""

import os
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from hyper_parallel.tools.dryrun.level1 import (
    _scope_checkpoint_dir,
    run_dry_run,
)
from hyper_parallel.trainer.config.dry_run import DryRunConfig

_SAVED_ENV_KEYS = ("RANK", "WORLD_SIZE", "LOCAL_RANK")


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


def _trainer_stack(calls):
    """Stub ``hyper_parallel.trainer.text_trainer.TextTrainer`` and the sidecar."""
    module = ModuleType("hyper_parallel.trainer.text_trainer")

    class _Trainer:
        def __init__(self, config):
            calls.append(("init", config))

        def train(self):
            calls.append(("train",))

    module.TextTrainer = _Trainer
    stack = ExitStack()
    stack.enter_context(
        patch.dict(sys.modules, {"hyper_parallel.trainer.text_trainer": module})
    )
    stack.enter_context(
        patch(
            "hyper_parallel.tools.dryrun.level1._start_codegen_sidecar",
            side_effect=lambda *args: calls.append(("sidecar", args)),
        )
    )
    return stack


class TestCheckpointDirScoping(unittest.TestCase):
    """Only the checkpoint directory receives a per-rank level."""

    def test_appends_the_rank_once(self):
        config = _config(SimpleNamespace(), checkpoint_dir="/out/ckpt")
        _scope_checkpoint_dir(config, 3)
        self.assertEqual(
            config.checkpoint.checkpoint_dir, str(Path("/out/ckpt") / "rank_3")
        )
        _scope_checkpoint_dir(config, 3)
        self.assertEqual(
            config.checkpoint.checkpoint_dir, str(Path("/out/ckpt") / "rank_3")
        )

    def test_leaves_empty_and_missing_values_alone(self):
        config = _config(SimpleNamespace())
        _scope_checkpoint_dir(config, 3)
        self.assertIsNone(config.checkpoint.checkpoint_dir)
        _scope_checkpoint_dir(SimpleNamespace(dry_run=SimpleNamespace()), 3)


class TestRunDryRunLevelOne(_EnvMixin, unittest.TestCase):
    """Level 1: one process builds the declared world and runs rank ``rank_id``."""

    def test_adopts_the_declared_identity_and_runs_the_trainer(self):
        os.environ.pop("RANK", None)
        os.environ.pop("WORLD_SIZE", None)
        os.environ.pop("LOCAL_RANK", None)
        calls = []
        config = _config(
            DryRunConfig(level=1, rank_id=3, world_size=8192), "/out/ckpt"
        )
        with _trainer_stack(calls):
            run_dry_run(config, ["--dry_run.level=1"])

        self.assertEqual([entry[0] for entry in calls], ["sidecar", "init", "train"])
        self.assertEqual(os.environ["RANK"], "3")
        self.assertEqual(os.environ["WORLD_SIZE"], "8192")
        self.assertEqual(os.environ["LOCAL_RANK"], "0")
        self.assertTrue(config.checkpoint.checkpoint_dir.endswith("rank_3"))

    def test_the_device_index_is_replaced_not_inherited(self):
        os.environ["LOCAL_RANK"] = "5"
        calls = []
        with _trainer_stack(calls):
            run_dry_run(_config(DryRunConfig(level=1, rank_id=3, world_size=8192)))
        self.assertEqual(os.environ["LOCAL_RANK"], "0")

    def test_a_single_process_launcher_is_accepted(self):
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        calls = []
        with _trainer_stack(calls):
            run_dry_run(_config(DryRunConfig(level=1, rank_id=7, world_size=8)))
        self.assertEqual(os.environ["RANK"], "7")
        self.assertEqual(os.environ["WORLD_SIZE"], "8")

    def test_a_hand_written_world_is_not_a_process_count(self):
        os.environ.pop("RANK", None)
        os.environ["WORLD_SIZE"] = "8192"
        calls = []
        with _trainer_stack(calls):
            run_dry_run(_config(DryRunConfig(level=1, rank_id=3, world_size=8192)))
        self.assertEqual(os.environ["RANK"], "3")
        self.assertEqual(os.environ["WORLD_SIZE"], "8192")

    def test_a_launch_with_peers_is_refused(self):
        os.environ["RANK"] = "5"
        os.environ["WORLD_SIZE"] = "8"
        with self.assertRaises(ValueError) as ctx:
            run_dry_run(_config(DryRunConfig(level=1, rank_id=3, world_size=8192)))
        self.assertIn("one process", str(ctx.exception))

    def test_an_unreadable_process_count_is_refused(self):
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "many"
        with self.assertRaises(ValueError) as ctx:
            run_dry_run(_config(DryRunConfig(level=1, rank_id=0, world_size=1)))
        self.assertIn("WORLD_SIZE", str(ctx.exception))

    def test_requires_a_unified_dry_run_block(self):
        for dry_run in (None, SimpleNamespace(level=1, rank_id=0, world_size=1)):
            with self.subTest(dry_run=dry_run):
                with self.assertRaises(ValueError):
                    run_dry_run(_config(dry_run))


class TestRunDryRunLevelZero(_EnvMixin, unittest.TestCase):
    """Level 0 bridges the unified block to the original FakeTensor runner."""

    def _fake_modules(self, calls):
        config_module = ModuleType("hyper_parallel.tools.dryrun.config")

        class _Snapshot:
            def __init__(self):
                calls.append(("snapshot",))

        class _LegacyConfig:
            def __init__(self, ranks, snapshot):
                self.ranks = ranks
                self.snapshot = snapshot

        config_module.DryRunConfig = _LegacyConfig
        config_module.DryRunSnapshotConfig = _Snapshot

        runtime_module = ModuleType("hyper_parallel.tools.dryrun.runtime")

        class _Runtime:
            def __init__(self, rank, world_size, local_rank):
                calls.append(("runtime", rank, world_size, local_rank))

        runtime_module.DryRunRuntime = _Runtime

        runner_module = ModuleType("hyper_parallel.tools.dryrun.runner")

        class _Runner:
            def __init__(self, config, runtime):
                calls.append(("runner_init", config, runtime))

            def run(self):
                calls.append(("runner_run",))

        runner_module.HyperModelsDryRunRunner = _Runner
        return {
            "hyper_parallel.tools.dryrun.config": config_module,
            "hyper_parallel.tools.dryrun.runtime": runtime_module,
            "hyper_parallel.tools.dryrun.runner": runner_module,
        }

    def test_bridges_to_the_legacy_runner_with_the_unified_identity(self):
        os.environ.pop("RANK", None)
        os.environ.pop("WORLD_SIZE", None)
        os.environ.pop("LOCAL_RANK", None)
        calls = []
        config = _config(DryRunConfig(level=0, rank_id=3, world_size=8192))
        with patch.dict(sys.modules, self._fake_modules(calls)):
            run_dry_run(config)

        self.assertEqual(calls[0], ("snapshot",))
        self.assertEqual(calls[1], ("runtime", 3, 8192, 0))
        runner_init = calls[2]
        self.assertEqual(runner_init[0], "runner_init")
        self.assertEqual(runner_init[1].dry_run.ranks, [3])
        self.assertEqual(type(runner_init[1].dry_run.snapshot).__name__, "_Snapshot")
        self.assertEqual(calls[3], ("runner_run",))
        # The unified block is restored after the legacy runner exits.
        self.assertIsInstance(config.dry_run, DryRunConfig)
        self.assertEqual(config.dry_run.level, 0)
        self.assertEqual(os.environ["RANK"], "3")
        self.assertEqual(os.environ["WORLD_SIZE"], "8192")
        self.assertEqual(os.environ["LOCAL_RANK"], "0")

    def test_refuses_a_multi_process_launch(self):
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "8"
        with self.assertRaises(ValueError):
            run_dry_run(_config(DryRunConfig(level=0, rank_id=0, world_size=8)))


if __name__ == "__main__":
    unittest.main()
