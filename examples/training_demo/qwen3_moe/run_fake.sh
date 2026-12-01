#!/bin/bash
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

# Level-1 dry run (fake collectives + real compute) of the qwen3_moe demo.
#
# Compute (kernels, allocator, weights, data) is real; collectives are local
# no-ops. The YAML's parallel configuration stays unchanged while one process
# stands for one logical rank of that world, so a single device (or even CPU
# for a smoke run) can exercise the full training step of an 8-rank topology.
#
# Usage:
#   ./run_fake.sh /path/to/Qwen3-30B-A3B [trainer overrides...]
#
# Identity is configuration, not environment:
#   DRY_WORLD_SIZE   rank count the real run would use (default 8, matching the
#                    YAML's tp2 x cp2 x ep2 x dp2 topology)
#   DRY_RANK_ID      global rank this process stands for (default 0, must be
#                    < DRY_WORLD_SIZE). Shard ownership, mesh coordinate and
#                    checkpoint offsets follow it.
#   LOCAL_RANK       the card this process occupies, independent of the logical
#                    rank: one process, one card. A narrowed
#                    ASCEND_RT_VISIBLE_DEVICES remaps it.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
OUTPUT_DIR="${PROJECT_ROOT}/output/training_demo"
DATA_ROOT="${OUTPUT_DIR}/data"

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 /path/to/Qwen3-30B-A3B [trainer overrides...]" >&2
    exit 1
fi
MODEL_PATH=$1
shift
MODEL_PATH=$(cd "${MODEL_PATH}" 2>/dev/null && pwd) || {
    echo "Model directory does not exist: ${MODEL_PATH}" >&2
    exit 1
}
if [[ ! -s "${MODEL_PATH}/config.json" ]]; then
    echo "Qwen3-30B-A3B config.json is missing: ${MODEL_PATH}/config.json" >&2
    exit 1
fi

cd "${PROJECT_ROOT}"
mkdir -p "${OUTPUT_DIR}" "${DATA_ROOT}"
if [[ ! -s "${DATA_ROOT}/parallel_online.jsonl" ]]; then
    python -m examples.training_demo.qwen3_moe.prepare_parallel_data \
        --output-dir "${DATA_ROOT}" \
        --num-samples 128 \
        --seq-length 128
fi

# --- dry-run switches --------------------------------------------------------
# 1. dry_run.level=1               -> fake collectives, real compute; the block
#    also selects training.backend=fake.
# 2. dry_run.world_size            -> declared rank count (default 8)
# 3. dry_run.rank_id               -> global rank this process stands for
#    (default 0).
# 4. LOCAL_RANK                    -> the card this process occupies, not the
#    logical rank: one process, one card.
# 5. memory.enable / mem_info      -> allocator snapshot (pickle) + peak stats
#    (per-step allocator accounting is real; NPU/HCCL resident memory is not
#     included - see examples/training_demo/README.md, "fake backend" section)
# 6. HP_COMM_TRACE=1               -> per-collective byte accounting, for
#    diagnosing a simulated OOM that the real run does not hit.
# -----------------------------------------------------------------------------

# Simulation identity is configuration, not environment: the values below are
# forwarded as dry_run.world_size / dry_run.rank_id. The old HP_FAKE_* names
# are still accepted here as a fallback so existing invocations keep working,
# but nothing in hyper_parallel reads them any more.
DRY_WORLD_SIZE="${DRY_WORLD_SIZE:-${HP_FAKE_WORLD_SIZE:-8}}"
DRY_RANK_ID="${DRY_RANK_ID:-${HP_FAKE_RANK:-0}}"

python -m examples.training_demo.train_text \
    "${SCRIPT_DIR}/train_parallel_online.yaml" \
    --model.config_path="${MODEL_PATH}" \
    --dataset.model_assets.tokenizer.pretrained_model_name_or_path="${MODEL_PATH}" \
    --dataset.data_path="${DATA_ROOT}/parallel_online.jsonl" \
    --dry_run.level=1 \
    --dry_run.world_size="${DRY_WORLD_SIZE}" \
    --dry_run.rank_id="${DRY_RANK_ID}" \
    --memory.enable=true \
    --memory.start_step=0 \
    --memory.end_step=1 \
    --memory.save_path="${OUTPUT_DIR}/memory_snapshot" \
    --memory.mem_info=true \
    "$@" \
    2>&1 | tee "${OUTPUT_DIR}/run_fake.log"
