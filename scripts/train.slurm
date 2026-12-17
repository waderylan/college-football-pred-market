#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --signal=B:USR1@60

set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "usage: train.slurm BUNDLE OUTPUT_ROOT TRIAL_ID [auto|cpu|cuda]" >&2
    exit 2
fi
bundle=$1
output=$2
trial=$3
device=${4:-auto}
if [[ ! $trial =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]]; then
    echo "invalid trial ID" >&2
    exit 2
fi

checkout=${SATLAB_ROOT:-${SLURM_SUBMIT_DIR:-}}
if [[ -n $checkout ]]; then
    script_dir="$checkout/scripts"
else
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
fi
python_bin=${SATLAB_PYTHON:-python}
scratch=${SLURM_TMPDIR:-${TMPDIR:-${TEMP:-/tmp}}}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-${OMP_NUM_THREADS:-1}}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-${MKL_NUM_THREADS:-1}}

result="$output/$trial"
checkpoint="$output/.checkpoints/$trial"
if [[ -d $result ]]; then
    exec "$python_bin" "$script_dir/train_bundle.py" --bundle "$bundle" --verify "$result"
fi

resume=()
if compgen -G "$checkpoint/fold-*.npz" >/dev/null; then
    resume+=(--resume)
fi

"$python_bin" "$script_dir/train_bundle.py" \
    --bundle "$bundle" --out "$result" --checkpoint "$checkpoint" \
    --device "$device" --scratch "$scratch" "${resume[@]}" &
worker=$!
trap 'kill -TERM "$worker" 2>/dev/null || true; wait "$worker" || true; exit 143' TERM INT USR1
wait "$worker"
