#!/bin/bash
#SBATCH --job-name=zeroshot_q257_ae
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:a100:1
#SBATCH --time=06:00:00
#SBATCH --mem=48G
#SBATCH --output=/scratch/s6207529/Thesis_Project_Final/models/qwen2.5-7b/logs/zeroshot_ae_%j.out
#SBATCH --error=/scratch/s6207529/Thesis_Project_Final/models/qwen2.5-7b/logs/zeroshot_ae_%j.err

export HF_HOME=/scratch/s6207529/hf_cache
export HUGGINGFACE_HUB_CACHE=/scratch/s6207529/hf_cache
export HF_HUB_OFFLINE=1

source /scratch/s6207529/venv/bin/activate
python /scratch/s6207529/Thesis_Project_Final/scripts/generation/run_zeroshot_qwen25_7b.py alternative_explanation
