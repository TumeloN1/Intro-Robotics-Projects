# Behavior Cloning for Continuous Control

Imitation learning project that trains PyTorch policies to reproduce expert behavior in MuJoCo/Gymnasium continuous-control environments.

## What It Implements

- Configurable MLP policy networks for discrete and continuous action spaces.
- Supervised behavior cloning with MSE loss against expert actions.
- Replay buffer storage and aligned random minibatch sampling.
- Rollout collection for training, evaluation, and video logging.
- Ant-v4 handling with contact-force observations to match expert data dimensions.

## Project Structure

```text
lab4/
  agents/bc_agent.py              # Behavior cloning agent wrapper
  policies/MLP_policy.py          # MLP policy and supervised update
  infrastructure/replay_buffer.py # Rollout storage and minibatch sampling
  infrastructure/rl_trainer.py    # Training loop and logging
  infrastructure/utils.py         # Rollout collection utilities
  scripts/run_lab4.py             # Main training entrypoint
results/                          # Selected lightweight progress CSVs
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

MuJoCo/Gymnasium environment setup may require platform-specific system dependencies.

## Run Behavior Cloning

Expert demonstration pickle files are not committed because they are large generated/binary artifacts. Place them under `lab4/expert_data/`, then run:

```bash
python lab4/scripts/run_lab4.py \
  --env_name Ant-v4 \
  --exp_name bc_ant \
  --n_iter 1 \
  --expert_data lab4/expert_data/expert_data_Ant-v2.pkl \
  --video_log_freq -1
```

## Results

Selected Ant-v4 progress logs are included in `results/`.

- Baseline run: `2561.0417` evaluation average return.
- Tuned run: `4687.5283` evaluation average return.
- Expert demonstration return: `4713.6533`.

The tuned policy reached about `99%` of the logged expert demonstration return on the selected run.
