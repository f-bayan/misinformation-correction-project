#!/bin/bash
#SBATCH --job-name=zeroshot_olmo_ts
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:a100:1
#SBATCH --time=06:00:00
#SBATCH --mem=48G
#SBATCH --output=/scratch/s6207529/Thesis_Project_Final/models/olmo3-7b/logs/zeroshot_ts_%j.out
#SBATCH --error=/scratch/s6207529/Thesis_Project_Final/models/olmo3-7b/logs/zeroshot_ts_%j.err

export HF_HOME=/scratch/s6207529/hf_cache
export HUGGINGFACE_HUB_CACHE=/scratch/s6207529/hf_cache
export HF_HUB_OFFLINE=1

source /scratch/s6207529/venv/bin/activate
pip install transformers>=4.57.0 --quiet
python /scratch/s6207529/Thesis_Project_Final/scripts/generation/run_zeroshot_olmo3_7b.py truth_sandwich
