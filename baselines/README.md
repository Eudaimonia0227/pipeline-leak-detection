# Baseline Models

This folder contains LSTM, Transformer, and MFCANN baselines for the `small` data loader.
Use `--data-path ./Data/smalldenoise` to train on the `smalldenoise` CSV folder while keeping the same train/validation/test split logic as the main model.

```powershell
D:\Software\Anaconda\envs\pytorch\python.exe .\baselines\train_baseline.py --baseline lstm --dataset small --mode tl --seed 2025 --data-path .\Data\smalldenoise

D:\Software\Anaconda\envs\pytorch\python.exe .\baselines\train_baseline.py --baseline transformer --dataset small --mode tl --seed 2025 --data-path .\Data\smalldenoise

D:\Software\Anaconda\envs\pytorch\python.exe .\baselines\train_baseline.py --baseline mfcann --dataset small --mode tl --seed 2025 --data-path .\Data\smalldenoise
```

Outputs:

- Metrics and predictions: `results/baselines/<run>/metrics.json`, `results/baselines/<run>/predictions.npz`
- Figures: `pic/figures_baselines/<run>/`
