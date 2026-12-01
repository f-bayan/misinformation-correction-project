#!/bin/bash
#SBATCH --job-name=dl_bart_mnli
#SBATCH --partition=gpushort
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --output=dl_bart_mnli_%j.out

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache, venv) and CODE_DIR (this code),
# or submit the job from the project folder to use the defaults.
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export WORK_DIR="${WORK_DIR:-$PROJECT_ROOT}"
export CODE_DIR="${CODE_DIR:-$PROJECT_ROOT/misinformation-correction-project}"

export HF_HOME=${WORK_DIR}/hf_cache

source ${WORK_DIR}/venv/bin/activate

python3 -c "
from huggingface_hub import snapshot_download
print('Downloading facebook/bart-large-mnli...')
snapshot_download(repo_id='facebook/bart-large-mnli', cache_dir='${WORK_DIR}/hf_cache')
print('Done!')
"
