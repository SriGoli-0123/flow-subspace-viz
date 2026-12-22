#!/usr/bin/env bash
#SBATCH --job-name=flow-viz
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail
source .venv/bin/activate
python -m scripts.generate --prompt "${PROMPT:-Three red apples and two green apples on a wooden table}" --output "outputs/${SLURM_JOB_ID:-run}"
python -m scripts.analyze "outputs/${SLURM_JOB_ID:-run}"
