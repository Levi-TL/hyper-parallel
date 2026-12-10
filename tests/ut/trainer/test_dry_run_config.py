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

These cases pin the decisions that are cheapest to get wrong later: what the
block may contain, which identities are impossible, and how the block
interacts with ``training.backend``. They are deliberately torch-free so they
run on any machine.
"""

import os
import unittest

from hyper_parallel.trainer.config.dry_run import DryRunConfig

import importlib.util

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestDryRunConfigIdentity(unittest.TestCase):
    """The block names one rank; it carries no topology and no other knob."""

    def test_rank_can_be_pinned(self):
        self.assertEqual(DryRunConfig(rank_id=8095).rank_id, 8095)

    def test_a_block_without_a_rank_cannot_be_built(self):
        # The block only exists in an enabled run, so its rank is required and
        # is checked here rather than later: a half-enabled block would read
        # like a simulation while every rank trained for real. Checked at
        # construction, so no half-enabled block can be carried around.
        with self.assertRaises(ValueError) as ctx:
            DryRunConfig()
        message = str(ctx.exception)
        self.assertIn("dry_run.rank_id", message)
        self.assertIn("enables", message)
        self.assertEqual(DryRunConfig(rank_id=32).rank_id, 32)

    def test_rejects_a_rank_of_the_wrong_type(self):
        # ``--dry_run.rank_id="3"`` reaches the block as a string; a comparison
        # against zero would raise TypeError far from the recipe line.
        with self.assertRaises(ValueError):
            DryRunConfig(rank_id="3")

    def test_rejects_negative_rank(self):
        with self.assertRaises(ValueError):
            DryRunConfig(rank_id=-1)

    def test_the_block_names_a_rank_and_a_world(self):
        # Two fields are the whole contract: which rank to stand for, and how
        # large the world is when the launch does not say.
        from dataclasses import fields

        self.assertEqual(
            [f.name for f in fields(DryRunConfig)], ["rank_id", "world_size"]
        )


class TestDryRunWorld(unittest.TestCase):
    """The simulated world comes from the recipe, or from the launcher."""

    def setUp(self):
        # A plain ``python -m ...`` launch writes no launcher variables. Cases
        # that want one set it themselves.
        self._saved = os.environ.pop("WORLD_SIZE", None)

    def tearDown(self):
        if self._saved is not None:
            os.environ["WORLD_SIZE"] = self._saved

    def test_world_can_be_declared(self):
        # A plain launch writes no WORLD_SIZE, so a single process standing for
        # a larger world has to declare one.
        self.assertEqual(DryRunConfig(rank_id=3, world_size=8192).world_size, 8192)

    def test_world_falls_back_to_the_launcher(self):
        # torchrun --nnodes=1 --nproc-per-node=8 writes 8; the block does not
        # have to repeat it.
        os.environ["WORLD_SIZE"] = "8"
        self.assertEqual(DryRunConfig(rank_id=3).world_size, 8)

    def test_declared_world_wins_over_the_launcher(self):
        # One process can stand for a world larger than the launch laid out.
        os.environ["WORLD_SIZE"] = "8"
        self.assertEqual(DryRunConfig(rank_id=3, world_size=8192).world_size, 8192)

    def test_world_stays_unset_without_a_launcher(self):
        # Nothing to resolve from: the block is accepted here and refused by
        # the configuration once every override is applied, where the message
        # can say how to fix it.
        self.assertIsNone(DryRunConfig(rank_id=3).world_size)

    def test_rejects_a_world_of_the_wrong_type(self):
        with self.assertRaises(ValueError):
            DryRunConfig(rank_id=0, world_size="8192")

    def test_rejects_a_world_below_one(self):
        with self.assertRaises(ValueError):
            DryRunConfig(rank_id=0, world_size=0)

    def test_rejects_an_unreadable_launcher_value(self):
        os.environ["WORLD_SIZE"] = "many"
        with self.assertRaises(ValueError) as ctx:
            DryRunConfig(rank_id=0)
        self.assertIn("WORLD_SIZE", str(ctx.exception))


@unittest.skipUnless(HAS_TORCH, "the trainer config tree imports torch")
class TestDryRunBackendCoupling(unittest.TestCase):
    """``dry_run.rank_id`` selects the fake backend; real backends are upgraded."""

    def _config(self, backend, rank_id=0):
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
        return replace(
            base, dry_run=DryRunConfig(rank_id=rank_id)
        )

    def test_every_real_backend_is_upgraded(self):
        # A recipe names the backend its platform really uses - hccl on
        # Ascend, nccl on CUDA, gloo on CPU. None of them argues against the
        # simulation, so all of them are replaced: otherwise the same
        # one-argument launch would work on CUDA and fail on Ascend.
        for backend in ("nccl", "hccl", "gloo"):
            with self.subTest(backend=backend):
                self.assertEqual(self._config(backend).training.backend, "fake")

    def test_explicit_fake_backend_is_kept(self):
        self.assertEqual(self._config("fake").training.backend, "fake")

    def test_fake_backend_without_a_dry_run_block_is_rejected(self):
        # The fake backend exists to serve a dry run only. Set on its own, every
        # process of the launch would run on fake collectives while none of them
        # takes the dry-run path, so the two names for one mode could disagree.
        from hyper_parallel.trainer.config.optimization import OptimizerConfig
        from hyper_parallel.trainer.config.target import Target
        from hyper_parallel.trainer.config.trainer import TrainerConfig
        from hyper_parallel.trainer.config.training import TrainingConfig

        with self.assertRaises(ValueError) as ctx:
            TrainerConfig(
                model=Target(lambda: None, target_path="test.model"),
                optimizer=OptimizerConfig(),
                training=TrainingConfig(backend="fake"),
            )
        self.assertIn("dry_run.rank_id", str(ctx.exception))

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


@unittest.skipUnless(HAS_TORCH, "the trainer config tree imports torch")
class TestDryRunRecipeRefusals(unittest.TestCase):
    """Settings needing peers a dry run does not have are refused by the recipe."""

    def _config(self, *, is_async=False, load_balance=None, restore_from=None):
        from dataclasses import replace

        from hyper_parallel.components.checkpoint.config import CheckpointingConfig
        from hyper_parallel.trainer.config.data import DataLoaderConfig
        from hyper_parallel.trainer.config.dry_run import DryRunConfig
        from hyper_parallel.trainer.config.optimization import OptimizerConfig
        from hyper_parallel.trainer.config.target import Target
        from hyper_parallel.trainer.config.trainer import TrainerConfig
        from hyper_parallel.trainer.config.training import TrainingConfig

        base = TrainerConfig(
            model=Target(lambda: None, target_path="test.model"),
            optimizer=OptimizerConfig(),
            training=TrainingConfig(backend="hccl"),
            dataloader=DataLoaderConfig(
                target=Target(lambda: None, target_path="test.loader")
            ),
        )
        return replace(
            base,
            checkpoint=CheckpointingConfig(is_async=is_async, restore_from=restore_from),
            dataloader=replace(base.dataloader, load_balance=load_balance),
            dry_run=DryRunConfig(rank_id=0),
        )

    def test_async_save_is_refused(self):
        # The persist child waits for one plan file per rank and a dry run
        # writes only its own. Found here, before a model exists, rather than
        # at the first save an epoch later.
        with self.assertRaises(ValueError) as ctx:
            self._config(is_async=True)
        self.assertIn("checkpoint.is_async", str(ctx.exception))

    def test_collective_loading_is_refused(self):
        # Collective loading builds real Gloo/HCCL data-plane groups that wait
        # for peers. Refused rather than left to hang when the loader is built.
        with self.assertRaises(ValueError) as ctx:
            self._config(load_balance={"balance_window_size": 8})
        self.assertIn("dataloader.load_balance", str(ctx.exception))

    def test_restore_is_refused(self):
        # Loading matches read plans across every rank of the job; one process
        # cannot say what it would read back.
        with self.assertRaises(ValueError) as ctx:
            self._config(restore_from="LATEST")
        self.assertIn("checkpoint.restore_from", str(ctx.exception))

    def test_a_plain_recipe_is_accepted(self):
        config = self._config()
        self.assertEqual(config.training.backend, "fake")
        self.assertFalse(config.checkpoint.is_async)
        self.assertIsNone(config.checkpoint.restore_from)


@unittest.skipUnless(HAS_TORCH, "the trainer config tree imports torch")
class TestDryRunCliOverride(unittest.TestCase):
    """``--dry_run.rank_id=N`` turns a recipe without a dry_run block into a simulation."""

    def _config(self):
        from hyper_parallel.trainer.config.optimization import OptimizerConfig
        from hyper_parallel.trainer.config.target import Target
        from hyper_parallel.trainer.config.trainer import TrainerConfig
        from hyper_parallel.trainer.config.training import TrainingConfig

        return TrainerConfig(
            model=Target(lambda: None, target_path="test.model"),
            optimizer=OptimizerConfig(),
            training=TrainingConfig(backend="hccl"),
        )

    def test_one_argument_turns_a_real_recipe_into_a_dry_run(self):
        # The recipe file is not edited: the CLI creates the block, and the
        # block selects the backend.
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides  # pylint: disable=protected-access

        config = _apply_typed_overrides(self._config(), ["--dry_run.rank_id=3"])
        self.assertEqual(config.dry_run.rank_id, 3)
        self.assertEqual(config.training.backend, "fake")

    def test_a_rank_of_none_still_fails(self):
        # The block is attached in one step, so it never exists without its
        # rank; the configuration's own rejection surfaces as a CLI error.
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides  # pylint: disable=protected-access
        from hyper_parallel.trainer.config.resolver import ConfigResolutionError

        with self.assertRaises(ConfigResolutionError) as ctx:
            _apply_typed_overrides(self._config(), ["--dry_run.rank_id=null"])
        self.assertIn("dry_run.rank_id", str(ctx.exception))

    def test_an_unknown_dry_run_field_is_rejected(self):
        from hyper_parallel.trainer.config.parser import _apply_typed_overrides  # pylint: disable=protected-access
        from hyper_parallel.trainer.config.resolver import ConfigResolutionError

        with self.assertRaises(ConfigResolutionError):
            _apply_typed_overrides(self._config(), ["--dry_run.level=1"])


class TestUnsetSectionOverride(unittest.TestCase):
    """Only ``dry_run`` may be created from the CLI; other unset sections still refuse."""

    def test_an_unset_section_is_still_not_selected_by_the_yaml(self):
        # The generic override path is the upstream one: addressing a section
        # the recipe did not select is an error, not a silently constructed default.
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
