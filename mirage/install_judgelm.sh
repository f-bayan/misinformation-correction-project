#!/bin/bash
#SBATCH --job-name=install_judgelm
#SBATCH --partition=gpushort
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --output=install_judgelm_%j.out
#SBATCH --error=install_judgelm_%j.err

# Paths: set PROJECT_ROOT (data and outputs), WORK_DIR (model cache, venv) and CODE_DIR (this code),
# or submit the job from the project folder to use the defaults.
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export WORK_DIR="${WORK_DIR:-$PROJECT_ROOT}"
export CODE_DIR="${CODE_DIR:-$PROJECT_ROOT/misinformation-correction-project}"

# Correct conda activation
source /cvmfs/hpc.rug.nl/versions/2023.01/rocky8/x86_64/amd/zen3/software/Anaconda3/2024.02-1/etc/profile.d/conda.sh
conda activate judgelm

# Verify activation
which python3
which pip3

# Install packages
pip3 install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
cd ${WORK_DIR}/JudgeLM
pip3 install -e .

echo "Testing imports..."
python3 -c "import torch; import transformers; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
echo "Installation complete!"
