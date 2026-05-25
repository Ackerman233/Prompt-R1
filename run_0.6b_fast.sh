#!/bin/bash
# ============================================================================
# Prompt-R1 训练启动脚本 (Qwen3-0.6B 加速版)
# 小模型 + 大 batch + 高 GPU 利用率，内存压力大幅降低
# ============================================================================

set -euo pipefail

# ======================== 可配置环境变量 ========================
CONDA_SH="/opt/conda/etc/profile.d/conda.sh"
CONDA_ENV="/opt/data/private/envs/promptr1"
PROJECT_DIR="/opt/data/private/src/Prompt-R1"

NUM_GPUS=${NUM_GPUS:-2}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NUM_GPUS-1)))}

BASE_MODEL=${BASE_MODEL:-"./Qwen/Qwen3-0.6B"}

# LLM Tool API
export LLM_TOOL_BASE_URL=${LLM_TOOL_BASE_URL:-"https://token-plan-cn.xiaomimimo.com/v1"}
export LLM_TOOL_MODEL=${LLM_TOOL_MODEL:-"mimo-v2.5"}
export LLM_TOOL_API_KEY=${LLM_TOOL_API_KEY:-"tp-c5n2nbq9ij7mzzs64hy9f97a95lyd4xpjk23o1b2qulj08yq"}

# 实验配置
PROJECT_NAME=${PROJECT_NAME:-"Prompt-R1"}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-"Prompt-R1-qwen3-0.6b"}
g'g
# 训练超参 — 0.6B 模型内存小，可以用更大 batch
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
SAVE_FREQ=${SAVE_FREQ:-10}
TEST_FREQ=${TEST_FREQ:-10}

# wandb
LOGGER=${LOGGER:-"console"}

# vLLM 配置 — 0.6B 模型显存占用小，可以提高利用率
TP_SIZE=${TP_SIZE:-${NUM_GPUS}}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.70}
N_REPEAT=${N_REPEAT:-3}
MAX_TURNS=${MAX_TURNS:-3}

# ======================== 日志配置 ========================
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/${EXPERIMENT_NAME}_${TIMESTAMP}.log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================"
echo "Prompt-R1 Training (2×A100, Qwen3-0.6B Fast)"
echo "  GPUs:           ${NUM_GPUS}"
echo "  Model:          ${BASE_MODEL}"
echo "  Experiment:     ${EXPERIMENT_NAME}"
echo "  Batch Size:     ${TRAIN_BATCH_SIZE}"
echo "  GPU Mem Util:   ${GPU_MEM_UTIL}"
echo "  n_repeat:       ${N_REPEAT}"
echo "  max_turns:      ${MAX_TURNS}"
echo "  Log file:       ${LOG_FILE}"
echo "============================================"

# 激活 conda
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

cd "${PROJECT_DIR}"

# ======================== 环境变量 ========================
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-0}
export NCCL_NET_GDR_LEVEL=${NCCL_NET_GDR_LEVEL:-2}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export TOKENIZERS_PARALLELISM=false

# ======================== Ray 启动 ========================
ray stop 2>/dev/null || true
sleep 2

# 禁用 Ray 内存监控，避免 checkpoint 保存时被杀（54GB 内存限制下必须关闭）
export RAY_memory_monitor_refresh_ms=${RAY_memory_monitor_refresh_ms:-0}

echo "[INFO] Starting Ray with ${NUM_GPUS} GPUs (memory monitor disabled)..."
ray start --head --num-gpus="${NUM_GPUS}"

trap "ray stop 2>/dev/null || true" EXIT

# ======================== 启动训练 ========================
echo "[INFO] Starting Prompt-R1 GRPO training (Qwen3-0.6B)..."

python3 -m promptr1_agent.src.main_agent \
    algorithm.adv_estimator=grpo \
    data.train_files=['dataset/train_data/train.parquet'] \
    data.val_files=['dataset/train_data/validation.parquet'] \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.max_prompt_length=4096 \
    data.max_response_length=4096 \
    data.max_response_length_single_turn=512 \
    actor_rollout_ref.model.path="${BASE_MODEL}" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="${TRAIN_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TP_SIZE}" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.stop_token_ids=[151645] \
    actor_rollout_ref.rollout.stop=[] \
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEM_UTIL}" \
    actor_rollout_ref.rollout.n_repeat="${N_REPEAT}" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.logger="[${LOGGER}]" \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.n_gpus_per_node="${NUM_GPUS}" \
    trainer.nnodes=1 \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.test_freq="${TEST_FREQ}" \
    trainer.total_epochs="${TOTAL_EPOCHS}" \
    trainer.val_before_train=True \
    trainer.log_val_generations=0 \
    tool.max_turns="${MAX_TURNS}" \
    tool.tools="['prompt']" \
    tool.max_tool_response_length=2048 \
    "$@"

echo "[INFO] Training completed."
