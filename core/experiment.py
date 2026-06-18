import os
from datetime import datetime
from typing import Any, Dict


def _sanitize(value: Any) -> str:
    text = str(value)
    safe_chars = []
    for char in text:
        if char.isalnum() or char in ["-", "_", "."]:
            safe_chars.append(char)
        else:
            safe_chars.append("-")
    return "".join(safe_chars)


def build_experiment_context(
    dataset_name: str,
    training_mode: str,
    seed: int,
    train_ratio: float,
    model_name: str,
    lr: float,
    num_epoch: int,
    base_result_dir: str = "results",
) -> Dict[str, str]:
    """Create per-run result directory named by dataset + timestamp."""
    os.makedirs(base_result_dir, exist_ok=True)

    run_tag = (
        f"{_sanitize(dataset_name)}"
        f"_{_sanitize(training_mode)}"
        f"_{_sanitize(model_name)}"
        f"_{seed}"
        f"_{_sanitize(train_ratio)}"
        f"_{_sanitize(lr)}"
        f"_{num_epoch}"
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_folder_name = f"{_sanitize(dataset_name)}_{timestamp}"
    result_dir = os.path.join(base_result_dir, result_folder_name)
    os.makedirs(result_dir, exist_ok=True)

    experiment_log_dir = os.path.join("experiments_logs", run_tag, timestamp)
    os.makedirs(experiment_log_dir, exist_ok=True)

    return {
        "dataset_name": _sanitize(dataset_name),
        "run_timestamp": timestamp,
        "run_tag": run_tag,
        "result_folder_name": result_folder_name,
        "result_dir": result_dir,
        "result_json_path": os.path.join(result_dir, "metrics.json"),
        "prediction_npz_path": os.path.join(result_dir, "predictions.npz"),
        "experiment_log_dir": experiment_log_dir,
    }
