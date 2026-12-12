#!/bin/bash
# One-time: a second environment with transformers for Depth Anything V2 and Qwen2.5-VL.
# The training environment (envs/nutri) is left untouched.
#   sbatch slurm/setup_vlm_env.sh
#SBATCH --job-name=nutri-vlmenv
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
BASE=/courses/CS7150.202710/students/yin.na1
ENV=$BASE/envs/vlm
export HF_HOME=$BASE/nutriscan-research/hf
module load explorer anaconda3/2024.06
if [[ ! -d $ENV ]]; then
    python -m venv "$ENV"
fi
source "$ENV/bin/activate"
pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install "transformers>=4.49,<5" accelerate pillow pandas numpy
python - <<'EOF'
from huggingface_hub import snapshot_download
for m in ["depth-anything/Depth-Anything-V2-Base-hf", "Qwen/Qwen2.5-VL-7B-Instruct"]:
    print("downloading", m, snapshot_download(m))
EOF
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
