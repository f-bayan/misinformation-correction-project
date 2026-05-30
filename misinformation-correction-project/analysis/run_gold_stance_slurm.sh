#!/bin/bash
#SBATCH --job-name=gold_stance
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/s6207529/Thesis_Project_Final/logs/gold_stance_%j.out
#SBATCH --error=/scratch/s6207529/Thesis_Project_Final/logs/gold_stance_%j.err

mkdir -p /scratch/s6207529/Thesis_Project_Final/logs

export HF_HOME=/scratch/s6207529/hf_cache

source /scratch/s6207529/venv/bin/activate

python3 /scratch/s6207529/Thesis_Project_Final/scripts/analysis/run_gold_stance.py

echo "Done!"
