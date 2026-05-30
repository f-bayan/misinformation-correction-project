#!/bin/bash
#SBATCH --job-name=dl_bart_mnli
#SBATCH --partition=gpushort
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --output=/scratch/s6207529/dl_bart_mnli_%j.out

export HF_HOME=/scratch/s6207529/hf_cache

source /scratch/s6207529/venv/bin/activate

python3 -c "
from huggingface_hub import snapshot_download
print('Downloading facebook/bart-large-mnli...')
snapshot_download(repo_id='facebook/bart-large-mnli', cache_dir='/scratch/s6207529/hf_cache')
print('Done!')
"
