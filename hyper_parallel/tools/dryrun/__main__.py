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
"""``python -m hyper_parallel.tools.dryrun <recipe.yaml> [overrides...]``

The single entry point for every simulation level. ``torchrun -n 1`` is the
recommended launch form because it makes the command look like a real run's;
nothing here depends on torchrun setting the environment, since the logical
identity comes from the configuration when it is written.

Level dispatch happens after the recipe is resolved, so an unsupported level is
rejected with the configuration loaded and the cause named - not with a
half-built process group.
"""

import sys
from typing import Optional, Sequence

from hyper_parallel.trainer.config.parser import parse_training_args


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Resolve the recipe and dispatch on ``dry_run.level``.

    Args:
        argv: Tokens excluding the program name; ``sys.argv[1:]`` when ``None``.

    Raises:
        SystemExit: The recipe has no ``dry_run`` block, or its level has no
            runner in this branch.
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    config = parse_training_args(tokens)

    dry_run = getattr(config, "dry_run", None)
    if dry_run is None:
        raise SystemExit(
            "This entry point runs simulations, but the recipe has no "
            "'dry_run:' block. Either add one (level: 1 is enough) or run "
            "scripts/train_lm.py for a real run."
        )

    # ``tokens[0]`` is the recipe path consumed by parse_training_args; the
    # rest are overrides the codegen sidecar also needs.
    overrides = tokens[1:]

    if dry_run.level == 1:
        from hyper_parallel.tools.dryrun.level1 import run_level1

        run_level1(config, overrides)
        return

    # Unreachable through DryRunConfig (it rejects level 0 today), kept so a
    # future level cannot silently fall through to level 1.
    raise SystemExit(
        f"dry_run.level={dry_run.level} has no runner in this branch. "
        "Available: 1 (fake collectives + real compute)."
    )


if __name__ == "__main__":
    main()
