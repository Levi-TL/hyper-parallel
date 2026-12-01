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
"""Level-1 assembly decisions: artifact scoping and sidecar metadata.

Level 1 is a normal trainer run with simulated collectives, so almost nothing
here is worth testing in isolation. What *is* worth testing is the set of
decisions a real run never makes and that fail silently when wrong: where the
artifacts of one simulated rank go, and what a reader is told about them.
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from hyper_parallel.tools.dryrun.level1 import (
    _assert_no_foreign_rank_artifacts,
    _scope_output_paths,
    _scoped,
    _write_simulation_meta,
)


def _config(root: Path, level: int = 1) -> SimpleNamespace:
    """Build the smallest object ``level1`` actually touches."""
    return SimpleNamespace(
        checkpoint=SimpleNamespace(checkpoint_dir=str(root / "checkpoints")),
        memory=SimpleNamespace(save_path=str(root / "memory_snapshot")),
        dry_run=SimpleNamespace(
            level=level,
            target_device="npu",
            snapshot=SimpleNamespace(path=str(root / "dry_run")),
        ),
    )


class TestRankScoping(unittest.TestCase):
    """One simulated rank per directory, decided before the first write."""

    def test_appends_the_rank_once(self):
        self.assertEqual(_scoped("outputs/run", 3), str(Path("outputs/run/rank_3")))
        # Idempotent: a recipe that already scopes its own path must not grow
        # a second suffix on the next call.
        self.assertEqual(
            _scoped("outputs/run/rank_3", 3), "outputs/run/rank_3"
        )

    def test_leaves_empty_values_alone(self):
        self.assertIsNone(_scoped(None, 3))
        self.assertEqual(_scoped("", 3), "")

    def test_every_shared_root_is_scoped(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            changes = _scope_output_paths(config, 7)

            self.assertEqual(
                set(changes),
                {
                    "checkpoint.checkpoint_dir",
                    "memory.save_path",
                    "dry_run.snapshot.path",
                },
            )
            for field, value in changes.items():
                self.assertTrue(value.endswith("rank_7"), f"{field}: {value}")

    def test_scoping_is_applied_in_place(self):
        # The trainer reads these attributes later; returning a mapping without
        # mutating the config would scope nothing.
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            _scope_output_paths(config, 2)
            self.assertTrue(config.checkpoint.checkpoint_dir.endswith("rank_2"))
            self.assertTrue(config.memory.save_path.endswith("rank_2"))
            self.assertTrue(config.dry_run.snapshot.path.endswith("rank_2"))


class TestForeignRankGuard(unittest.TestCase):
    """Two ranks writing one directory is caught at startup, not after hours."""

    def test_missing_directory_is_not_a_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            _assert_no_foreign_rank_artifacts(
                {"checkpoint.checkpoint_dir": str(Path(tmp) / "absent")}, rank=3
            )

    def test_own_rank_files_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            step = Path(tmp) / "global_step_1"
            step.mkdir(parents=True)
            (step / "_rank3_.safetensors").write_bytes(b"x")
            (step / "_rank3_.bytes").write_bytes(b"y")
            _assert_no_foreign_rank_artifacts(
                {"checkpoint.checkpoint_dir": tmp}, rank=3
            )

    def test_foreign_rank_file_is_rejected_with_the_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            step = Path(tmp) / "global_step_1"
            step.mkdir(parents=True)
            (step / "_rank5_.safetensors").write_bytes(b"x")
            with self.assertRaises(RuntimeError) as ctx:
                _assert_no_foreign_rank_artifacts(
                    {"checkpoint.checkpoint_dir": tmp}, rank=3
                )
            message = str(ctx.exception)
            self.assertIn("rank 3", message)
            self.assertIn("_rank5_", message)


class TestSimulationMetadata(unittest.TestCase):
    """Simulation facts go to a sidecar, not into the log body."""

    def test_sidecar_records_basis_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            scoped = _scope_output_paths(config, 8095)
            _write_simulation_meta(config, rank=8095, world_size=8096, scoped_paths=scoped)

            path = Path(scoped["dry_run.snapshot.path"]) / "simulation_meta.json"
            self.assertTrue(path.is_file())
            meta = json.loads(path.read_text(encoding="utf-8"))

            self.assertEqual(meta["level"], 1)
            self.assertEqual(meta["comm"], "simulated")
            # The basis is the whole point: a level-1 number is a real
            # allocator reading, a level-0 one would not be.
            self.assertEqual(meta["basis"], "real_allocator")
            self.assertEqual(meta["rank_id"], 8095)
            self.assertEqual(meta["world_size"], 8096)
            self.assertIn("scoped_paths", meta)

    def test_falls_back_to_the_checkpoint_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(Path(tmp))
            config.dry_run.snapshot.path = None
            scoped = _scope_output_paths(config, 0)
            _write_simulation_meta(config, rank=0, world_size=8, scoped_paths=scoped)
            self.assertTrue(
                (Path(scoped["checkpoint.checkpoint_dir"]) / "simulation_meta.json").is_file()
            )

    def test_writes_nothing_without_any_root(self):
        config = SimpleNamespace(
            checkpoint=SimpleNamespace(checkpoint_dir=None),
            memory=SimpleNamespace(save_path=None),
            dry_run=SimpleNamespace(
                level=1,
                target_device="npu",
                snapshot=SimpleNamespace(path=None),
            ),
        )
        # A warning, not an exception: the run itself is still valid.
        _write_simulation_meta(config, rank=0, world_size=1, scoped_paths={})


if __name__ == "__main__":
    unittest.main()
