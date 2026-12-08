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
"""Aggregate trainer configuration tree.

Split from ``auto_models/trainer/config.py`` in stage 7 (05 §15.2.5);
class name, fields and defaults are unchanged.
"""

from dataclasses import dataclass, field, fields
from typing import Any, List, Literal, Optional

from hyper_parallel.models.build_options import CompileConfig, FSDP2Config
from hyper_parallel.components.checkpoint.config import CheckpointingConfig
from hyper_parallel.high_availability.config import RecoveryConfig
from hyper_parallel.components.ops.catalog import builtin_registry

from hyper_parallel.trainer.config.data import DataLoaderConfig, DatasetConfig
from hyper_parallel.trainer.config.optimization import (
    MixedPrecisionConfig,
    OptimizerConfig,
)
from hyper_parallel.trainer.config.parallelism import (
    AcceleratorConfig,
    ActivationCheckpointConfig,
    PlanOverride,
)
from hyper_parallel.trainer.config.target import Target, _serialize_config_value
from hyper_parallel.trainer.config.stress_detect import StressDetectConfig
from hyper_parallel.trainer.config.dry_run import DryRunConfig
from hyper_parallel.trainer.config.training import (
    DebugConfig,
    MemoryConfig,
    ModelIntegrationConfig,
    ProfilingConfig,
    TrainingConfig,
    WandbConfig,
)


@dataclass
class TrainerConfig:
    """Resolved component tree; runtime objects are built by the task trainer."""

    model: Target[Any]
    optimizer: OptimizerConfig

    lr_scheduler: Optional[Target[Any]] = None
    loss_fn: Optional[Target[Any]] = None
    # Final floating-point dtype after model weights are loaded or initialized
    # from scratch. None preserves the dtype produced by the initialization path.
    model_init_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # parallelism configs
    accelerator: AcceleratorConfig = field(default_factory=AcceleratorConfig)
    fsdp_config: FSDP2Config = field(default_factory=FSDP2Config)
    plan_overrides: List[PlanOverride] = field(default_factory=list)
    mixed_precision: MixedPrecisionConfig = field(
        default_factory=MixedPrecisionConfig
    )
    activation_checkpoint: ActivationCheckpointConfig = field(
        default_factory=ActivationCheckpointConfig
    )
    activation_swap: Literal["none", "attention"] = "none"
    compile: CompileConfig = field(default_factory=CompileConfig)

    # data
    dataset: Optional[DatasetConfig] = None
    dataloader: Optional[DataLoaderConfig] = None
    packed_sequence: Optional[Any] = None

    checkpoint: CheckpointingConfig = field(default_factory=CheckpointingConfig)
    worker_recovery: Optional[RecoveryConfig] = None
    debug: DebugConfig = field(default_factory=DebugConfig)
    model_integration: ModelIntegrationConfig = field(default_factory=ModelIntegrationConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    dry_run: Optional[DryRunConfig] = None
    """Simulation block. ``None`` means a real run. When present it must carry
    ``rank_id`` - that value is the switch that selects the fake backend and
    the one global rank this launch simulates (see
    ``hyper_parallel.trainer.config.dry_run``)."""
    wandb: WandbConfig = field(default_factory=WandbConfig)
    profiler: ProfilingConfig = field(default_factory=ProfilingConfig)
    stress_detect: StressDetectConfig = field(default_factory=StressDetectConfig)
    magi: Optional[Any] = None
    peft: Optional[Any] = None
    ops: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate combinations that span multiple config sections."""
        builtin_registry.validate_selections(self.ops)
        if self.dry_run is not None:
            # ``dry_run.rank_id`` is the switch: it names the one global rank
            # this launch simulates, and asking for a simulation *is* asking
            # for the fake backend - the block only describes which rank of
            # which world this process is, and a real collective would
            # immediately contradict it. A block without a rank is therefore a
            # half-enabled run, which must fail rather than quietly train for
            # real while the recipe reads like a simulation.
            if self.dry_run.rank_id is None:
                raise ValueError(
                    "dry_run.rank_id is what enables the simulation: it names "
                    "the one global rank this launch simulates, and every other "
                    "process of the same launch exits. Set it (for example "
                    "--dry_run.rank_id=0) to simulate, or remove the dry_run "
                    "block to run for real."
                )
            # A recipe names the backend its platform really uses: ``hccl`` on
            # Ascend, ``nccl`` on CUDA, ``gloo`` on CPU. None of those is an
            # argument *against* the simulation --- replacing real collectives
            # is exactly what this block asks for --- so every one of them is
            # upgraded in place. Only upgrading the "nccl" field default would
            # make the one-argument launch fail on every Ascend recipe, which
            # is the platform this runs on.
            if self.training.backend != "fake":
                self.training.backend = "fake"
            # Both settings ask for peers a dry run does not have: the async
            # persist child waits for one plan file per rank, and collective
            # loading builds real Gloo/HCCL data-plane groups. The recipe says
            # which of them is on, so refuse it here -- building the loader or
            # reaching the first save is a long way into a run to find out.
            for setting, selected, fix in (
                ("checkpoint.is_async", self.checkpoint.is_async,
                 "set checkpoint.is_async=false"),
                (
                    "dataloader.load_balance",
                    self.dataloader is not None and self.dataloader.load_balance is not None,
                    "remove dataloader.load_balance",
                ),
            ):
                if selected:
                    raise ValueError(
                        f"{setting} needs peers that a dry run does not have: {fix}, "
                        "or run without dry_run.rank_id."
                    )
            # Loading matches read plans across every rank of the job, and a dry
            # run is a single process: what it would read back is undefined.
            if self.checkpoint.restore_from is not None:
                raise ValueError(
                    "checkpoint.restore_from cannot be used with dry_run: loading "
                    "matches read plans across every rank of the job, and a dry run "
                    "is one process. Remove checkpoint.restore_from to simulate, or "
                    "run for real."
                )
        elif self.training.backend == "fake":
            # The other half of the rule above. The fake backend exists to
            # serve a dry run only: written by hand, every process of the launch
            # would run on fake collectives while none of them takes the dry-run
            # path (the entry points dispatch on the ``dry_run`` block).
            raise ValueError(
                "training.backend='fake' is selected by dry_run.rank_id and must "
                "not be set on its own. Add --dry_run.rank_id=<rank> to simulate "
                "one rank, or name a real backend (nccl, hccl or gloo)."
            )
        if (
            self.compile.enabled
            and not self.compile.selects_graph_compiler()
            and self.accelerator.pp_size > 1
        ):
            raise ValueError("compile is not supported together with pipeline parallelism")
        reduce_dtype = self.fsdp_config.mix_precision.reduce_dtype
        if self.optimizer.fp32_main_params and reduce_dtype != "float32":
            raise ValueError(
                "optimizer.fp32_main_params=true requires "
                "fsdp_config.mix_precision.reduce_dtype='float32'; "
                f"got {reduce_dtype!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the resolved trainer configuration for logging."""
        return {
            config_field.name: _serialize_config_value(
                getattr(self, config_field.name)
            )
            for config_field in fields(self)
        }


def save_configs(config: TrainerConfig, output_dir: str) -> None:
    """Accept trainer config persistence requests without writing files.

    Args:
        config: Resolved trainer configuration.
        output_dir: Intended configuration output directory.
    """
    del config, output_dir
