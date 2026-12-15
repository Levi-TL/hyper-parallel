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
"""Configuration-level contract of the unified dry_run block (issue #2007).

The block has three fields - ``level``, ``rank_id`` and ``world_size`` - and
its presence is the switch. ``level: 0`` selects the original FakeTensor
logical-memory dry run (fake collectives + fake compute); ``level: 1`` selects
the single-process fake-PG run (fake collectives + real compute).
"""

import importlib.util
import unittest

from hyper_parallel.trainer.config.dry_run import (
    DryRunConfig,
    LEVEL_FAKE_COMM_FAKE_COMPUTE,
    LEVEL_FAKE_COMM_REAL_COMPUTE,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestDryRunConfigIdentity(unittest.TestCase):
    """The block names one rank of one simulated world and a simulation level."""

    def test_block_fields_are_level_rank_and_world(self):
        from dataclasses import fields

        self.assertEqual(
            [field.name for field in fields(DryRunConfig)],
            ["level", "rank_id", "world_size"],
        )

    def test_level_defaults_to_one(self):
        config = DryRunConfig(rank_id=3, world_size=8)
        self.assertEqual(config.level, LEVEL_FAKE_COMM_REAL_COMPUTE)
        self.assertTrue(config.is_level_one)
        self.assertFalse(config.is_level_zero)

    def test_level_zero_is_accepted(self):
        config = DryRunConfig(level=0, rank_id=0, world_size=8)
        self.assertTrue(config.is_level_zero)
        self.assertEqual(config.level, LEVEL_FAKE_COMM_FAKE_COMPUTE)

    def test_rank_and_world_are_required(self):
        with self.assertRaises(ValueError) as ctx:
            DryRunConfig(world_size=8)
        self.assertIn("dry_run.rank_id", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            DryRunConfig(rank_id=3)
        self.assertIn("dry_run.world_size", str(ctx.exception))

    def test_rejects_rank_outside_world(self):
        with self.assertRaises(ValueError) as ctx:
            DryRunConfig(level=1, rank_id=8, world_size=8)
        self.assertIn("inside the simulated world", str(ctx.exception))
        with self.assertRaises(ValueError):
            DryRunConfig(level=0, rank_id=9, world_size=8)

    def test_rejects_invalid_field_types_and_values(self):
        for kwargs in (
            {"level": 2, "rank_id": 0, "world_size": 8},
            {"level": True, "rank_id": 0, "world_size": 8},
            {"level": "1", "rank_id": 0, "world_size": 8},
            {"level": 1, "rank_id": "3", "world_size": 8},
            {"level": 1, "rank_id": True, "world_size": 8},
            {"level": 1, "rank_id": -1, "world_size": 8},
            {"level": 1, "rank_id": 0, "world_size": 0},
            {"level": 1, "rank_id": 0, "world_size": "8"},
            {"level": 1, "rank_id": 0, "world_size": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    DryRunConfig(**kwargs)


@unittest.skipUnless(HAS_TORCH, "the trainer config tree imports torch")
class TestTrainerConfigDryRun(unittest.TestCase):
    """How the block couples to ``training.backend`` and recipe refusals."""

    @staticmethod
    def _target():
        return None

    def _config(self, *, dry_run=None, backend="hccl", is_async=False,
                load_balance=None, restore_from=None):
        from dataclasses import replace

        from hyper_parallel.components.checkpoint.config import CheckpointingConfig
        from hyper_parallel.trainer.config.data import DataLoaderConfig
        from hyper_parallel.trainer.config.optimization import OptimizerConfig
        from hyper_parallel.trainer.config.target import Target
        from hyper_parallel.trainer.config.trainer import TrainerConfig
        from hyper_parallel.trainer.config.training import TrainingConfig

        base = TrainerConfig(
            model=Target(self._target, target_path="test.model"),
            optimizer=OptimizerConfig(Target(self._target, target_path="test.optimizer")),
            training=TrainingConfig(backend=backend),
            dataloader=DataLoaderConfig(target=Target(self._target, target_path="test.loader")),
        )
        return replace(
            base,
            checkpoint=CheckpointingConfig(is_async=is_async, restore_from=restore_from),
            dataloader=replace(base.dataloader, load_balance=load_balance),
            **({} if dry_run is None else {"dry_run": dry_run}),
        )

    def test_unified_mapping_becomes_a_dry_run_config(self):
        config = self._config(dry_run={"level": 0, "rank_id": 3, "world_size": 8})
        self.assertIsInstance(config.dry_run, DryRunConfig)
        self.assertEqual(config.dry_run.level, 0)
        self.assertEqual(config.dry_run.rank_id, 3)
        self.assertEqual(config.dry_run.world_size, 8)

    def test_every_real_backend_is_upgraded(self):
        for backend in ("nccl", "hccl", "gloo"):
            with self.subTest(backend=backend):
                config = self._config(
                    dry_run=DryRunConfig(level=1, rank_id=0, world_size=8),
                    backend=backend,
                )
                self.assertEqual(config.training.backend, "fake")

    def test_fake_backend_without_a_dry_run_block_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            self._config(backend="fake")
        self.assertIn("dry_run", str(ctx.exception))

    def test_legacy_mapping_is_preserved_for_the_original_flow(self):
        legacy = {"ranks": [0], "snapshot": {"path": "outputs/dry_run", "stack_depth": 64}}
        config = self._config(dry_run=dict(legacy), backend="gloo")
        self.assertEqual(config.dry_run, legacy)
        self.assertEqual(config.training.backend, "gloo")

    def test_unknown_unified_field_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            self._config(dry_run={"level": 0, "rank_id": 0, "world_size": 8, "ranks": [0]})
        self.assertIn("invalid dry_run configuration", str(ctx.exception))

    def test_level_one_refuses_features_that_need_peers(self):
        for kwargs, needle in (
            ({"is_async": True}, "checkpoint.is_async"),
            ({"load_balance": {"balance_window_size": 8}}, "dataloader.load_balance"),
            ({"restore_from": "LATEST"}, "checkpoint.restore_from"),
        ):
            with self.subTest(needle=needle):
                with self.assertRaises(ValueError) as ctx:
                    self._config(
                        dry_run=DryRunConfig(level=1, rank_id=0, world_size=8),
                        **kwargs,
                    )
                self.assertIn(needle, str(ctx.exception))

    def test_level_zero_keeps_the_original_recipe_accepted(self):
        config = self._config(
            dry_run=DryRunConfig(level=0, rank_id=0, world_size=8),
            is_async=True,
            load_balance={"balance_window_size": 8},
            restore_from="LATEST",
        )
        self.assertEqual(config.dry_run.level, 0)
        self.assertEqual(config.training.backend, "fake")

    def test_a_plain_recipe_is_left_alone(self):
        config = self._config(backend="hccl")
        self.assertIsNone(config.dry_run)
        self.assertEqual(config.training.backend, "hccl")


@unittest.skipUnless(HAS_TORCH, "the trainer config tree imports torch")
class TestDryRunCliOverrides(unittest.TestCase):
    """CLI overrides build or update the block with unified fields."""

    @staticmethod
    def _target():
        return None

    def _config(self):
        from hyper_parallel.trainer.config.optimization import OptimizerConfig
        from hyper_parallel.trainer.config.target import Target
        from hyper_parallel.trainer.config.trainer import TrainerConfig
        from hyper_parallel.trainer.config.training import TrainingConfig

        return TrainerConfig(
            model=Target(self._target, target_path="test.model"),
            optimizer=OptimizerConfig(Target(self._target, target_path="test.optimizer")),
            training=TrainingConfig(backend="hccl"),
        )

    def test_cli_creates_the_block_in_any_token_order(self):
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides

        config = _apply_typed_overrides(
            self._config(),
            ["--dry_run.rank_id=3", "--dry_run.level=1", "--dry_run.world_size=8"],
        )
        self.assertIsInstance(config.dry_run, DryRunConfig)
        self.assertEqual(
            (config.dry_run.level, config.dry_run.rank_id, config.dry_run.world_size),
            (1, 3, 8),
        )
        self.assertEqual(config.training.backend, "fake")

    def test_cli_updates_an_existing_block(self):
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides

        base = self._config()
        base.dry_run = DryRunConfig(level=1, rank_id=0, world_size=8)
        base.training.backend = "fake"
        config = _apply_typed_overrides(base, ["--dry_run.level=0", "--dry_run.rank_id=2"])
        self.assertEqual(config.dry_run.level, 0)
        self.assertEqual(config.dry_run.rank_id, 2)
        self.assertEqual(config.dry_run.world_size, 8)

    def test_cli_rejects_unknown_dry_run_field(self):
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides
        from hyper_parallel.trainer.config.resolver import ConfigResolutionError

        for token in ("--dry_run.ranks=0", "--dry_run.snapshot.path=x", "--dry_run.bogus=1"):
            with self.subTest(token=token):
                with self.assertRaises(ConfigResolutionError):
                    _apply_typed_overrides(self._config(), [token])

    def test_cli_reports_an_incomplete_block(self):
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides
        from hyper_parallel.trainer.config.resolver import ConfigResolutionError

        for tokens in (
            ["--dry_run.rank_id=3"],
            ["--dry_run.world_size=8"],
            ["--dry_run.level=1", "--dry_run.rank_id=8", "--dry_run.world_size=8"],
        ):
            with self.subTest(tokens=tokens):
                with self.assertRaises(ConfigResolutionError):
                    _apply_typed_overrides(self._config(), tokens)

    def test_cli_keeps_legacy_block_overrides_for_the_original_flow(self):
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides

        base = self._config()
        base.dry_run = {"ranks": [0], "snapshot": {"path": "outputs/dry_run", "stack_depth": 64}}
        config = _apply_typed_overrides(
            base,
            ["--dry_run.ranks=[3]", "--dry_run.snapshot.path=/tmp/dry", "--dry_run.snapshot.stack_depth=8"],
        )
        self.assertEqual(config.dry_run["ranks"], [3])
        self.assertEqual(config.dry_run["snapshot"], {"path": "/tmp/dry", "stack_depth": 8})
        self.assertEqual(config.training.backend, "hccl")


class TestUnsetSectionOverride(unittest.TestCase):
    """Only ``dry_run`` may be created from the CLI; other unset sections refuse."""

    def test_an_unset_section_is_still_not_selected_by_the_yaml(self):
        from dataclasses import dataclass
        from typing import Optional

        from hyper_parallel.trainer.config.resolver import (
            ConfigResolutionError,
            replace_override_path,
        )

        @dataclass
        class _Section:
            level: int = 1

        @dataclass
        class _Root:
            section: Optional[_Section] = None

        with self.assertRaises(ConfigResolutionError):
            replace_override_path(_Root(), ["section", "level"], 0, path="")


if __name__ == "__main__":
    unittest.main()
