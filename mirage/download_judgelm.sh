#!/bin/bash
#SBATCH --job-name=dl_judgelm
#SBATCH --partition=gpushort
#SBATCH --gres=gpu:a100:1
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --output=dl_judgelm_%j.out

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache, venv) and CODE_DIR (this code),
# or submit the job from the project folder to use the defaults.
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export WORK_DIR="${WORK_DIR:-$PROJECT_ROOT}"
export CODE_DIR="${CODE_DIR:-$PROJECT_ROOT/misinformation-correction-project}"

source /cvmfs/hpc.rug.nl/versions/2023.01/rocky8/x86_64/amd/zen3/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate judgelm

python3 -c "
from huggingface_hub import snapshot_download
print('Downloading JudgeLM-13B weights...')
snapshot_download(
    repo_id='BAAI/JudgeLM-13B-v1.0',
    cache_dir='${WORK_DIR}/hf_cache',
    ignore_patterns=['*.md', '*.txt']
)
print('Done!')
"
