#!/usr/bin/env bash
set -euo pipefail

plan=$(readlink -f -- "${1:?Pass a registered development plan}")
gpu=${2:?Pass a physical GPU index}
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
base=$(dirname -- "$project")
v0="$base/pyrua_lean/versions/pyrualean-r5-api-v0"
id=$(basename "$plan" .json)
[[ "$id" =~ ^mscale_hybrid_seed[0-9]+$ ]]
seed=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["seed"])' "$plan")
unset PYRUALEAN_LAYOUT PYRUALEAN_FIXED_PROGRAM PYRUALEAN_SKILL_FILE PYRUALEAN_USE_REMAINING_BUDGET
export EVO_V0_ROOT="$v0" PYRUALEAN_JOB_ROOT="$project"
export PYRUALEAN_R5_SOURCE_DIR="$project/experiments/marker_hybrid_entrypoint"
export EVO_HYBRID_DEVELOPMENT_PLAN="$plan" PYRUALEAN_SEED="$seed" PYRUALEAN_MAX_DECISIONS=30
export EVO_HYBRID_CODEX_BIN="$base/pyrua_lean/deps/codex-0.171.0/node_modules/.bin/codex"
export EVO_HYBRID_CODEX_HOME="$base/pyrua_lean/private/codex-personal-v0"
export EVO_HYBRID_UPSTREAM_SOURCE="$base/pyrualean-baseline/PyRUA-Lean/src"
export PYRUALEAN_MODEL=gpt-6.2-sol PYRUALEAN_REASONING=xhigh
export PYRUALEAN_SAM3_PYTHON="$base/pyrualean-baseline/envs/policy/bin/python"
export PYRUALEAN_SAM3_CHECKPOINT="$base/pyrualean-baseline/checkpoints/sam3.pt"
exec bash "$v0/run_episode.sh" L2-01 "$id" "$gpu" --smoke
