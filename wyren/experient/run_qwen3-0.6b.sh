set -x

# 在 bash 脚本开头添加
export WANDB_API_KEY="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"  # 替换为你的实际key
export WANDB_PROJECT="verl_grpo_example_gsm8k"  # 项目名，与trainer.project_name一致
export WANDB_ENTITY="wyren726-east-china-normal-university"  # 你的WandB用户名或团队名

# 然后在现有的python命令前添加
WANDB_API_KEY=$WANDB_API_KEY \
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.kl_ctrl.kl_coef=0.01 \
  data.train_files=/root/autodl-tmp/wyren/data/train.parquet \
  data.val_files=/root/autodl-tmp/wyren/data/test.parquet \
  data.train_batch_size=256 \
  data.max_prompt_length=512 \
  data.max_response_length=512 \
  data.filter_overlong_prompts=True \
  data.truncation=error \
  data.shuffle=False \
  actor_rollout_ref.model.path="/root/autodl-tmp/wyren/model/Qwen3-0.6B" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.model.lora_rank=32 \
  actor_rollout_ref.model.lora_alpha=32 \
  actor_rollout_ref.model.target_modules=all-linear \
  actor_rollout_ref.actor.optim.lr=5e-5 \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.grad_clip=1.0 \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
  actor_rollout_ref.rollout.n=5 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  trainer.critic_warmup=0 \
  trainer.logger='["console","wandb"]' \
  trainer.project_name=qwen3_grpo_gsm8k \
  trainer.experiment_name=exp_lr_5e-5 \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.total_epochs=10 \
  trainer.total_training_steps=100 \
  trainer.save_freq=50 \
  trainer.test_freq=5 \
  trainer.val_before_train=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
  2>&1 | tee training.log

https://github.com/wyren726/GRPO.git