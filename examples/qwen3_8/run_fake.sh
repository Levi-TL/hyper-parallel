#!/usr/bin/env bash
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

# Level-1 dry run (fake collectives + real compute) of the qwen3_8
# (Qwen3.8-27B) online recipe.
#
# Compute (kernels, allocator, weights, data) is real; collectives are local
# no-ops. The recipe's parallel configuration (FSDP dp_shard=8 x cp=2 on 8
# ranks) stays unchanged while one process stands for one logical rank of that
# world, so a single device exercises the full training step of the 8-rank
# topology.
#
# Usage:
#   ./run_fake.sh /path/to/Qwen3.8-27B /path/to/decif-30k.jsonl [overrides...]
#
# Identity is configuration, not environment:
#   DRY_WORLD_SIZE   rank count the real run of this recipe would use
#                    (default 8, matching the FSDP+CP topology). Written to
#                    dry_run.world_size; note that this is a declared value -
#                    a single process cannot infer 8 from its environment.
#   DRY_RANK_ID      global rank this process stands for (default 0, must be
#                    < DRY_WORLD_SIZE). Shard ownership, mesh coordinate and
#                    checkpoint offsets follow it, so `DRY_RANK_ID=3
#                    ./run_fake.sh ...` exercises rank 3's shards on whatever
#                    card this process occupies.
#   ASCEND_RT_VISIBLE_DEVICES
#                    passed through untouched: narrowing it to one card (e.g.
#                    0) plus LOCAL_RANK=0 is what pins the run to that card.
#                    There is no separate device knob.
#
# Outputs are scoped per rank (outputs/.../rank_<id>/) so an external
# scheduler can run several ranks against this one recipe without collisions.
#
# Typical overrides (recipe defaults are train_iters=100, save_steps=10):
#   --training.train_iters=2 --checkpoint.save_steps=1   # short smoke run
#
# What a successful run proves: the recipe launches under a logical 8-rank
# world, rank-local memory is measured by the real NPU allocator, and the
# DCP checkpoint can be saved from a single process. It does NOT prove
# loss equivalence, throughput, communication overlap, or SPMD numerical
# correctness — escalate to a real 8-card run for those.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)
OUTPUT_DIR="${PROJECT_ROOT}/outputs/qwen3_8/fake_run"

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 /path/to/Qwen3.8-27B /path/to/dataset.jsonl [overrides...]" >&2
    exit 1
fi
MODEL_PATH=$1
DATA_PATH=$2
shift 2

MODEL_PATH=$(cd "${MODEL_PATH}" 2>/dev/null && pwd) || {
    echo "Model directory does not exist: ${MODEL_PATH}" >&2
    exit 1
}
if [[ ! -s "${MODEL_PATH}/config.json" ]]; then
    echo "Qwen3.8-27B config.json is missing: ${MODEL_PATH}/config.json" >&2
    exit 1
fi
if [[ ! -s "${DATA_PATH}" ]]; then
    echo "Dataset file does not exist: ${DATA_PATH}" >&2
    exit 1
fi

cd "${PROJECT_ROOT}"
mkdir -p "${OUTPUT_DIR}"

# --- dry-run switches --------------------------------------------------------
# 1. dry_run.level=1               -> fake collectives, real compute. The block
#    also forces training.backend=fake; a real backend in the same recipe is
#    rejected instead of silently overridden.
# 2. dry_run.world_size            -> declared rank count (default 8). Fed
#    explicitly to init_process_group, because the fake backend skips env
#    rendezvous and would otherwise create a -1/-1 world.
# 3. dry_run.rank_id               -> global rank this process stands for
#    (default 0).
# 4. LOCAL_RANK                    -> the card this process occupies, never the
#    logical rank: one process owns one card. To keep the process from being
#    able to touch any other card at all, narrow the visible list:
#    ASCEND_RT_VISIBLE_DEVICES=3 makes card 3 device 0 of this process.
# 5. memory.enable / mem_info      -> allocator snapshot (pickle) + peak stats
#    (per-step allocator accounting is real; NPU/HCCL resident memory and
#     communication buffers are NOT included - expect that gap vs a real
#     8-card run; see the README "fake backend" notes in
#     examples/training_demo/README.md).
# 6. HP_COMM_TRACE=1               -> per-collective byte accounting. Use it
#    when a simulated run OOMs where the real run fits: it names the operator
#    whose request scales with world_size.
# -----------------------------------------------------------------------------
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1800}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-1800}

# Simulation identity is configuration, not environment: the values below are
# forwarded as dry_run.world_size / dry_run.rank_id. The old HP_FAKE_* names
# are still accepted here as a fallback so existing invocations keep working,
# but nothing in hyper_parallel reads them any more.
DRY_WORLD_SIZE="${DRY_WORLD_SIZE:-${HP_FAKE_WORLD_SIZE:-8}}"
DRY_RANK_ID="${DRY_RANK_ID:-${HP_FAKE_RANK:-0}}"

python3 -m hyper_parallel.tools.dryrun \
    "${PROJECT_ROOT}/hyper_parallel/models/qwen3_8/recipes/train_online.yaml" \
    --model.pretrained_model_name_or_path="${MODEL_PATH}" \
    --dataset.model_assets.tokenizer.pretrained_model_name_or_path="${MODEL_PATH}" \
    --dataset.model_assets.tokenizer.local_files_only=true \
    --dataset.data_path="${DATA_PATH}" \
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
