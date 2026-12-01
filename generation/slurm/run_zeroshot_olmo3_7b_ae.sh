#!/bin/bash
#SBATCH --job-name=zeroshot_olmo_ae
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:a100:1
#SBATCH --time=06:00:00
#SBATCH --mem=48G
#SBATCH --output=models/olmo3-7b/logs/zeroshot_ae_%j.out
#SBATCH --error=models/olmo3-7b/logs/zeroshot_ae_%j.err

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache, venv) and CODE_DIR (this code),
# or submit the job from the project folder to use the defaults.
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export WORK_DIR="${WORK_DIR:-$PROJECT_ROOT}"
export CODE_DIR="${CODE_DIR:-$PROJECT_ROOT/misinformation-correction-project}"

export HF_HOME=${WORK_DIR}/hf_cache
export HUGGINGFACE_HUB_CACHE=${WORK_DIR}/hf_cache
export HF_HUB_OFFLINE=1

source ${WORK_DIR}/venv/bin/activate
pip install transformers>=4.57.0 --quiet
python ${CODE_DIR}/generation/run_zeroshot_olmo3_7b.py alternative_explanation
