#!/bin/bash
#SBATCH --job-name=prompt-r1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8               # 每节点 GPU 数 (根据实际修改)
#SBATCH --cpus-per-task=64          # CPU 核数
#SBATCH --mem=256G                  # 内存
#SBATCH --time=72:00:00             # 最大运行时间
#SBATCH --partition=gpu             # 队列/分区名 (根据集群修改)
#SBATCH --output=logs/%x_%j.out     # 标准输出日志
#SBATCH --error=logs/%x_%j.err      # 错误日志
#SBATCH --exclusive                 # 独占节点 (可选, 避免资源争抢)

# ======================== 集群适配 ========================
# 如果集群使用 module 加载 CUDA, 取消注释:
# module load cuda/12.1
# module load nccl/2.18

# ======================== 可配置变量 ========================
export NUM_GPUS=8
export BASE_MODEL="./Qwen/Qwen3-4B"
export EXPERIMENT_NAME="Prompt-R1-qwen3-4b-gpt-4o-mini"

# LLM Tool API (训练时调用的大模型)
export LLM_TOOL_BASE_URL="http://192.168.80.1:8006/v1"
export LLM_TOOL_MODEL="gpt-oss-20b"
export LLM_TOOL_API_KEY="EMPTY"

# 如果需要 wandb, 设置 key:
# export WANDB_API_KEY="your_wandb_key"

# 创建日志目录
mkdir -p logs

# ======================== 执行训练 ========================
bash run.sh
