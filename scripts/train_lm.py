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
"""Language-model training entry point for the AutoModel workflow."""

import sys

from hyper_parallel.codegen.train_sidecar import start_codegen_sidecar
from hyper_parallel.trainer.config import TrainerConfig
from hyper_parallel.trainer.config.parser import parse_training_args
from hyper_parallel.trainer.text_trainer import TextTrainer


def main() -> None:
    """Resolve configured components and execute language-model training."""
    config: TrainerConfig = parse_training_args()
    from hyper_parallel.trainer.config.dry_run import DryRunConfig  # pylint: disable=C0415

    if isinstance(getattr(config, "dry_run", None), DryRunConfig):
        # Same recipe, same command as a real run; the unified dry_run block
        # turns it into a simulation of the declared rank/world. Dispatching
        # here keeps scripts/train_lm.py usable for both, instead of forcing
        # users to remember a second entry point.
        from hyper_parallel.tools.dryrun import run_dry_run  # pylint: disable=C0415

        run_dry_run(config, sys.argv[2:])
        return
    start_codegen_sidecar(config._yaml_path, sys.argv[2:])  # pylint: disable=protected-access
    trainer = TextTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
