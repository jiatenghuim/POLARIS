# POLARIS-SAC V1

POLARIS is an independent off-policy continuous-control implementation derived from the research ideas in UGR. It keeps a long-term SAC replay buffer separate from a recent complete-trajectory window, trains a weighted GraphSAGE Beta teacher on the recent graph, distills a state-only Beta potential, and dynamically relabels sampled replay rewards with a frozen target potential.

The implementation does not import or modify any UGR source file.

## Structure

```text
POLARIS/
├── Main.py
├── Cfgs/POLARIS_SAC.yaml
├── Algos/        # SAC, POLARIS process, graph construction, potential training
├── Mods/         # Actor, critics, GraphSAGE teacher, state-only student
├── Envs/         # Gymnasium loader and delayed-reward wrapper
├── Data/         # Transition types, replay buffer, recent trajectory window
├── Utils/        # Administrator, configuration helpers, recorder
└── Test/         # Unit and integration tests
```

## Run

Use a Python environment containing PyTorch and Gymnasium. In the current workspace, the `rl2` Conda environment is compatible:

```powershell
E:\Anaconda3\envs\rl2\python.exe F:\Research\POLARIS\Main.py `
  --config F:\Research\POLARIS\Cfgs\POLARIS_SAC.yaml
```

Useful overrides:

```powershell
E:\Anaconda3\envs\rl2\python.exe F:\Research\POLARIS\Main.py `
  --seed 1 --device cuda:0 --ablation A2 --total-env-steps 3000000
```

The terminal displays a `tqdm` progress bar by default. It reports completed environment steps, elapsed time, ETA, current phase, episode number, active and most recent raw returns, latest evaluation return, SAC update count, and frozen potential version. Configure it under `log_cfg`:

```yaml
log_cfg:
  use_tqdm: true
  tqdm_mininterval_seconds: 0.5
  tqdm_refresh_env_steps: 100
```

Use `--no-progress` when running in a non-interactive batch system.

Final evaluation and checkpoint selection use raw episodic environment return only. Shaped rewards are computed after replay sampling and are never written back to replay.

## Delayed MuJoCo benchmark

The six MuJoCo-v5 configurations use the SORS-style delayed-reward protocol by
default and release accumulated rewards every 20 steps. No extra delayed
environment IDs are registered.

Run the original dense benchmark:

    python Main.py --config Cfgs\Hopper.yaml --reward-mode dense

Run delayed reward with a chosen interval:

    python Main.py --config Cfgs\Hopper.yaml --reward-mode delayed --reward-delay-steps 20

Only the training environment is wrapped. Deterministic evaluation always uses
the original dense MuJoCo-v5 environment. The dense per-step reward in
info["ground_truth_reward"] is diagnostic only; replay, the graph teacher, the
student, and SAC receive only the benchmark reward returned by env.step.

## Ablations

| Mode | Configuration |
|---|---|
| A0 | Standard SAC, potential disabled |
| A1 | State-only student directly fits normalized returns |
| A2 | Full Graph Teacher + Student POLARIS |
| A3 | Online Student without a frozen target snapshot |
| A4 | Graph without similarity edges |
| A5 | Graph without temporal edges |
| A6 | Teacher mean-MSE objective instead of Beta NLL |

Select a mode with `--ablation A0` through `--ablation A6`, or set `alg_cfg.ablation` in YAML.

## Tests

```powershell
Set-Location F:\Research\POLARIS
E:\Anaconda3\envs\rl2\python.exe -m unittest discover -s Test -p "*_Test.py" -v
```
