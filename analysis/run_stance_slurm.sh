#!/bin/bash
#SBATCH --job-name=stance
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:a100:1
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --output=logs/stance_%j.out
#SBATCH --error=logs/stance_%j.err

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache, venv) and CODE_DIR (this code),
# or submit the job from the project folder to use the defaults.
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export WORK_DIR="${WORK_DIR:-$PROJECT_ROOT}"
export CODE_DIR="${CODE_DIR:-$PROJECT_ROOT/misinformation-correction-project}"

MODEL=$1
GEN=$2

export HF_HOME=${WORK_DIR}/hf_cache
export HF_HUB_OFFLINE=1

source ${WORK_DIR}/venv/bin/activate

python3 ${CODE_DIR}/analysis/run_stance_detection.py $MODEL $GEN

echo "Done: $MODEL $GEN"
