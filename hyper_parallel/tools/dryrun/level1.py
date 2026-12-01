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
"""Level 1: fake collectives with real compute.

What this module does is deliberately small. It does not build a trainer, does
not replace the loop and does not mock tensors: level 1 keeps every kernel, the
allocator, the weights and the data real, and only the collectives are local
no-ops. So the run *is* a normal ``TextTrainer`` run, and the only things this
module owns are the decisions a real run never has to make:

* which rank of which world this process stands for (a real run reads it from
  the launcher);
* where the artifacts go, so that several ranks driven by an external
  scheduler do not overwrite each other;
* what a reader needs to know to not mistake this for a real run.

The last one goes to a sidecar file rather than the log body on purpose: the
log keeps the same lines and field positions as a real run (that is what makes
a diff meaningful), while the simulation-specific facts live next door.
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Sequence

from hyper_parallel.distributed.fake_backend import resolve_fake_identity

logger = logging.getLogger(__name__)

#: ``_rank3_.safetensors`` / ``_rank3_.bytes`` - the per-rank DCP layout.
_RANK_FILE = re.compile(r"_rank(\d+)_\.")

#: Simulation-only facts a reader must not have to infer from odd numbers.
_SIMULATION_META = "simulation_meta.json"


def run_level1(config: Any, overrides: Sequence[str] = ()) -> None:
    """Run one simulated rank with real compute.

    Args:
        config: Resolved ``TrainerConfig`` whose ``dry_run`` block is set. The
            block already forced ``training.backend="fake"`` at configuration
            time, so nothing here re-checks that.
        overrides: Remaining CLI overrides, forwarded to the codegen sidecar
            exactly as ``scripts/train_lm.py`` does.

    Raises:
        ValueError: ``config.dry_run`` is missing.
        RuntimeError: The scoped output directory already holds another
            rank's per-rank files, which means two ranks are writing to one
            path.
    """
    dry_run = getattr(config, "dry_run", None)
    if dry_run is None:
        raise ValueError(
            "run_level1 requires a dry_run configuration block; pass a recipe "
            "with a 'dry_run:' section."
        )

    # Resolve the identity before touching anything else: it decides where
    # artifacts go, and writing the first file into a shared path only to move
    # it later would race with a sibling rank doing the same.
    rank, world_size = resolve_fake_identity(dry_run.world_size, dry_run.rank_id)
    scoped_paths = _scope_output_paths(config, rank)
    _assert_no_foreign_rank_artifacts(scoped_paths, rank)
    _write_simulation_meta(config, rank, world_size, scoped_paths)

    _start_codegen_sidecar(config, overrides)

    # Before the trainer is built: mesh construction already issues
    # collectives, and an oversized one there is exactly what this catches.
    tracing = _install_comm_trace(dry_run)

    # Imported late: this module is reachable from the package root, and the
    # trainer pulls in the whole parallel stack.
    from hyper_parallel.trainer.text_trainer import TextTrainer

    try:
        TextTrainer(config).train()
    finally:
        if tracing:
            from hyper_parallel import _comm_trace

            _comm_trace.report()


def _install_comm_trace(dry_run: Any) -> bool:
    """Enable collective accounting when asked for it, or when a ceiling is set."""
    from hyper_parallel import _comm_trace

    ceiling = getattr(dry_run, "max_collective_bytes", None)
    if not _comm_trace.enabled_by_env() and ceiling is None:
        return False
    return _comm_trace.install(max_bytes=ceiling)


def _scoped(value: Any, rank: int) -> Any:
    """Append ``rank_{n}`` to one output root, idempotently."""
    if not value:
        return value
    path = Path(str(value))
    if path.name == f"rank_{rank}":
        return value
    return str(path / f"rank_{rank}")


def _scope_output_paths(config: Any, rank: int) -> Dict[str, str]:
    """Give every shared output root a rank suffix.

    A real run has one process per rank and the launcher gives each its own
    directory layout. A simulated run is one process per rank as well, but an
    external scheduler starts several of them against the *same* recipe file,
    so a path that is fine for a real run becomes a collision here. Scoping by
    rank makes "run ranks 0,198,6075,8095" four independent runs instead of
    four writers fighting over one directory.

    Returns:
        Mapping of ``section.field`` to the scoped path, for the sidecar
        metadata (so a reader can find the artifacts).
    """
    changes: Dict[str, str] = {}

    def apply(label: str, holder: Any, field: str) -> None:
        value = getattr(holder, field, None)
        if not value:
            return
        scoped = _scoped(value, rank)
        setattr(holder, field, scoped)
        changes[label] = scoped

    checkpoint = getattr(config, "checkpoint", None)
    if checkpoint is not None:
        apply("checkpoint.checkpoint_dir", checkpoint, "checkpoint_dir")

    memory = getattr(config, "memory", None)
    if memory is not None:
        apply("memory.save_path", memory, "save_path")

    snapshot = getattr(config.dry_run, "snapshot", None)
    if snapshot is not None:
        apply("dry_run.snapshot.path", snapshot, "path")

    return changes


def _assert_no_foreign_rank_artifacts(scoped_paths: Dict[str, str], rank: int) -> None:
    """Fail when a scoped directory already holds another rank's files.

    Scoping already separates ranks, so this can only trigger when somebody
    pointed two runs at one path by hand (or reused a directory from a
    different world). Failing here is much cheaper than discovering after a
    multi-hour run that a checkpoint was overwritten: the per-rank filenames
    carry the rank, so the evidence is unambiguous.
    """
    offenders = []
    for label, path in scoped_paths.items():
        directory = Path(path)
        if not directory.is_dir():
            continue
        # Two levels covers ``<root>/global_step_N/_rankN_.safetensors``
        # without walking a whole output tree.
        for entry in directory.glob("*/*"):
            match = _RANK_FILE.search(entry.name)
            if entry.is_file() and match and int(match.group(1)) != rank:
                offenders.append(f"{label}: {entry}")
    if offenders:
        raise RuntimeError(
            "Refusing to write simulated artifacts into a directory that "
            f"already holds another rank's files (this process is rank {rank}):\n  "
            + "\n  ".join(offenders[:10])
            + "\nPoint dry_run at a fresh directory, or give each rank its own "
            "checkpoint_dir."
        )


def _write_simulation_meta(
    config: Any,
    rank: int,
    world_size: int,
    scoped_paths: Dict[str, str],
) -> None:
    """Write the sidecar that keeps simulation facts out of the log body."""
    snapshot = getattr(config.dry_run, "snapshot", None)
    root = getattr(snapshot, "path", None)
    if not root:
        root = scoped_paths.get("checkpoint.checkpoint_dir")
    if not root:
        logger.warning(
            "No snapshot path and no checkpoint directory; simulation metadata "
            "is not written. Set dry_run.snapshot.path to keep it."
        )
        return

    directory = Path(str(root))
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        "level": config.dry_run.level,
        "comm": "simulated",
        "basis": "real_allocator",
        "world_size": world_size,
        "rank_id": rank,
        "target_device": config.dry_run.target_device,
        "scoped_paths": scoped_paths,
        "note": (
            "Collectives are local no-ops, so gradients are not synchronized "
            "across ranks and throughput is not a real run's. Memory figures "
            "are this rank's real allocator usage (basis=real_allocator); "
            "they exclude HCCL/CANN resident buffers the same way the real "
            "run's allocator figures do."
        ),
    }
    path = directory / _SIMULATION_META
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Simulation metadata written to %s", path)


def _start_codegen_sidecar(config: Any, overrides: Sequence[str]) -> None:
    """Start the codegen sidecar exactly like ``scripts/train_lm.py``."""
    yaml_path = getattr(config, "_yaml_path", None)
    if not yaml_path:
        return
    from hyper_parallel.codegen.train_sidecar import start_codegen_sidecar

    start_codegen_sidecar(yaml_path, list(overrides))
