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
"""Configuration-level contract of the dry_run block (no torch required).

These cases pin the decisions that are cheapest to get wrong later: which
levels exist, which identity combinations are impossible, and how the block
interacts with ``training.backend``. They are deliberately torch-free so they
run on any machine.
"""

import unittest

from hyper_parallel.trainer.config.dry_run import (
    DryRunConfig,
    DryRunSnapshotConfig,
)

import importlib.util

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestDryRunConfigLevels(unittest.TestCase):
    """Level selection is a closed set and level 0 has no runner yet."""

    def test_defaults_to_level_one(self):
        config = DryRunConfig()
        self.assertEqual(config.level, 1)
        self.assertIsNone(config.rank_id)
        self.assertIsNone(config.world_size)

    def test_level_zero_fails_instead_of_running_level_one(self):
        # The whole point: a user who asks for fake compute must not silently
        # get real compute, because the resulting memory numbers would look
        # authoritative while measuring something else.
        with self.assertRaises(ValueError) as ctx:
            DryRunConfig(level=0)
        self.assertIn("level=0", str(ctx.exception))
        self.assertIn("not", str(ctx.exception))

    def test_unknown_level_is_rejected(self):
        for level in (2, -1, 99):
            with self.assertRaises(ValueError):
                DryRunConfig(level=level)


class TestDryRunConfigIdentity(unittest.TestCase):
    """A rank outside the declared world cannot be simulated."""

    def test_accepts_a_rank_inside_a_large_world(self):
        config = DryRunConfig(rank_id=8095, world_size=8096)
        self.assertEqual((config.rank_id, config.world_size), (8095, 8096))

    def test_rejects_rank_at_or_beyond_world_size(self):
        with self.assertRaises(ValueError):
            DryRunConfig(rank_id=8, world_size=8)
        with self.assertRaises(ValueError):
            DryRunConfig(rank_id=9, world_size=8)

    def test_rejects_negative_rank_and_non_positive_world(self):
        with self.assertRaises(ValueError):
            DryRunConfig(rank_id=-1)
        with self.assertRaises(ValueError):
            DryRunConfig(world_size=0)

    def test_rank_without_world_size_is_allowed(self):
        # The world size may come from the launcher; the range check then
        # happens at resolve time, where the value is finally known.
        self.assertEqual(DryRunConfig(rank_id=3).rank_id, 3)


class TestDryRunSnapshotConfig(unittest.TestCase):
    """Snapshot settings stay inside the documented range."""

    def test_defaults(self):
        snapshot = DryRunSnapshotConfig()
        self.assertEqual(snapshot.path, "outputs/dry_run")
        self.assertEqual(snapshot.stack_depth, 64)

    def test_bounds(self):
        self.assertEqual(DryRunSnapshotConfig(stack_depth=0).stack_depth, 0)
        self.assertEqual(DryRunSnapshotConfig(stack_depth=256).stack_depth, 256)
        for bad in (-1, 257):
            with self.assertRaises(ValueError):
                DryRunSnapshotConfig(stack_depth=bad)

    def test_none_path_disables_artifacts(self):
        self.assertIsNone(DryRunSnapshotConfig(path=None).path)


@unittest.skipUnless(HAS_TORCH, "the trainer config tree imports torch")
class TestDryRunBackendCoupling(unittest.TestCase):
    """``dry_run`` selects the fake backend; a real backend is a conflict."""

    def _config(self, backend):
        from dataclasses import replace

        from hyper_parallel.trainer.config.dry_run import DryRunConfig
        from hyper_parallel.trainer.config.optimization import OptimizerConfig
        from hyper_parallel.trainer.config.target import Target
        from hyper_parallel.trainer.config.trainer import TrainerConfig
        from hyper_parallel.trainer.config.training import TrainingConfig

        base = TrainerConfig(
            model=Target(lambda: None, target_path="test.model"),
            optimizer=OptimizerConfig(),
            training=TrainingConfig(backend=backend),
        )
        return replace(base, dry_run=DryRunConfig(level=1))

    def test_default_backend_is_upgraded_to_fake(self):
        # "nccl" is the field default and therefore indistinguishable from "not
        # written", so asking for a dry run upgrades it silently.
        self.assertEqual(self._config("nccl").training.backend, "fake")

    def test_explicit_fake_backend_is_kept(self):
        self.assertEqual(self._config("fake").training.backend, "fake")

    def test_explicit_real_backend_is_a_conflict(self):
        with self.assertRaises(ValueError) as ctx:
            self._config("hccl")
        self.assertIn("dry_run", str(ctx.exception))

    def test_absent_block_leaves_a_real_run_alone(self):
        from hyper_parallel.trainer.config.optimization import OptimizerConfig
        from hyper_parallel.trainer.config.target import Target
        from hyper_parallel.trainer.config.trainer import TrainerConfig
        from hyper_parallel.trainer.config.training import TrainingConfig

        config = TrainerConfig(
            model=Target(lambda: None, target_path="test.model"),
            optimizer=OptimizerConfig(),
            training=TrainingConfig(backend="nccl"),
        )
        self.assertIsNone(config.dry_run)
        self.assertEqual(config.training.backend, "nccl")


class TestOptionalSectionOverride(unittest.TestCase):
    """An unset ``Optional[dataclass]`` section can be created from the CLI."""

    def test_cli_can_create_an_unset_section(self):
        # This is what makes "same recipe for real and simulated runs" work:
        # the YAML stays untouched and the CLI turns the run into a simulation.
        from dataclasses import dataclass
        from typing import Optional

        from hyper_parallel.trainer.config.resolver import replace_override_path

        @dataclass
        class _Section:
            level: int = 1

        @dataclass
        class _Root:
            section: Optional[_Section] = None

        updated = replace_override_path(_Root(), ["section", "level"], 0, path="")
        self.assertIsNotNone(updated.section)
        self.assertEqual(updated.section.level, 0)

    def test_required_field_still_refuses_automatic_creation(self):
        # A section with a required field has no sensible default; inventing a
        # half-configured instance would move the failure somewhere far away.
        from dataclasses import dataclass
        from typing import Optional

        from hyper_parallel.trainer.config.resolver import (
            ConfigResolutionError,
            replace_override_path,
        )

        @dataclass
        class _Strict:
            required: int

        @dataclass
        class _Root:
            section: Optional[_Strict] = None

        with self.assertRaises(ConfigResolutionError):
            replace_override_path(_Root(), ["section", "required"], 1, path="")


if __name__ == "__main__":
    unittest.main()
