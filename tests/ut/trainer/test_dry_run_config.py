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

import unittest

from hyper_parallel.trainer.config.dry_run import DryRunConfig

import importlib.util

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestDryRunConfigIdentity(unittest.TestCase):
    """The block names one rank; it carries no topology and no other knob."""

    def test_rank_can_be_pinned(self):
        self.assertEqual(DryRunConfig(rank_id=8095).rank_id, 8095)

    def test_rank_is_the_switch_not_a_default(self):
        # ``None`` is the unset state that keeps a launch real; the switch is
        # flipped by writing the rank, on the CLI or in the recipe.
        self.assertIsNone(DryRunConfig().rank_id)
        self.assertEqual(DryRunConfig(rank_id=32).rank_id, 32)

    def test_rejects_negative_rank(self):
        with self.assertRaises(ValueError):
            DryRunConfig(rank_id=-1)

    def test_rank_id_is_the_only_field(self):
        # One field is the whole contract: set it and the launch is a
        # simulation of that rank. Extra knobs here would each need a
        # branch in the real code path.
        from dataclasses import fields

        self.assertEqual([f.name for f in fields(DryRunConfig)], ["rank_id"])

    def test_world_size_is_not_a_config_field(self):
        # The world size has exactly one source: ``WORLD_SIZE``, written by the
        # launcher. A field here would let the recipe and the process list
        # disagree about the topology, and the resulting shard arithmetic would
        # silently describe a world that is not running.
        from dataclasses import fields

        self.assertNotIn("world_size", {f.name for f in fields(DryRunConfig)})
        with self.assertRaises(TypeError):
            DryRunConfig(world_size=8096)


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

    def test_a_block_without_a_rank_is_rejected(self):
        # Half-enabled is the worst state: the recipe reads like a simulation
        # while every rank trains for real. The rank is the switch, so its
        # absence must fail instead of degrading quietly.
        with self.assertRaises(ValueError) as ctx:
            self._config("hccl", rank_id=None)
        message = str(ctx.exception)
        self.assertIn("dry_run.rank_id", message)
        self.assertIn("enables", message)

    def test_explicit_fake_backend_is_kept(self):
        self.assertEqual(self._config("fake").training.backend, "fake")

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
