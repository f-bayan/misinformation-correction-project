#!/bin/bash
#SBATCH --job-name=gold_stance
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/gold_stance_%j.out
#SBATCH --error=logs/gold_stance_%j.err

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache, venv) and CODE_DIR (this code),
# or submit the job from the project folder to use the defaults.
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export WORK_DIR="${WORK_DIR:-$PROJECT_ROOT}"
export CODE_DIR="${CODE_DIR:-$PROJECT_ROOT/misinformation-correction-project}"

mkdir -p ${PROJECT_ROOT}/logs

export HF_HOME=${WORK_DIR}/hf_cache

source ${WORK_DIR}/venv/bin/activate

python3 ${CODE_DIR}/analysis/run_gold_stance.py

echo "Done!"
