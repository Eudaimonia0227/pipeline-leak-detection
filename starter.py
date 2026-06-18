import argparse
import os
import time

import numpy as np
import torch

from config_files import get_config
from core import build_experiment_context, setup_experiment_logger
from dataloader import get_data_generator
from models import MFCANN
from trainer import Trainer


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train MFCANN on a selected dataset.")
    parser.add_argument("--dataset", default="small", help="Dataset name, for example: small, seadata, binnanpro")
    parser.add_argument("--mode", default="tl", choices=["sl", "ft", "tl"], help="Training mode")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed")
    parser.add_argument("--model", default="mfcann", help="Model name for experiment tagging")
    parser.add_argument("--data-path", dest="data_path", default=None, help="Optional custom data path")
    parser.add_argument("--seq-len", dest="seq_len", type=int, default=None, help="Sequence length")
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--train-ratio", dest="train_ratio", type=float, default=None, help="Keep ratio for the training split")
    parser.add_argument("--epochs", dest="num_epoch", type=int, default=None, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--window-stride", dest="window_stride", type=int, default=None, help="Window stride for CSV datasets")
    parser.add_argument("--load-from", dest="load_from", default=None, help="Checkpoint directory for fine-tuning")
    return parser.parse_args()


def apply_overrides(config, args):
    override_fields = [
        "data_path",
        "seq_len",
        "batch_size",
        "train_ratio",
        "num_epoch",
        "lr",
        "window_stride",
    ]
    for field in override_fields:
        value = getattr(args, field, None)
        if value is not None:
            setattr(config, field, value)
    return config


def maybe_load_finetune_weights(model, training_mode, device, logger, load_from=None):
    if training_mode != "ft":
        return

    logger.info("========== Running fine-tune ==========")
    if load_from is None:
        logger.warning("No pretraining checkpoint directory was provided, skipping weight loading.")
        return

    checkpoint_path = os.path.join(load_from, "ckp_last.pt")
    if not os.path.exists(checkpoint_path):
        logger.warning(f"Checkpoint not found: {checkpoint_path}. Skipping weight loading.")
        return

    checkpoint = torch.load(checkpoint_path, map_location=device)
    pretrained_dict = checkpoint["model_state_dict"]
    model_dict = model.state_dict()

    pretrained_dict = {k: v for k, v in pretrained_dict.items() if "logits" not in k}
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    logger.info(f"Loaded pretrained weights from: {checkpoint_path}")


def main():
    args = parse_args()
    dataset_name = args.dataset.lower()
    training_mode = args.mode
    model_name = args.model
    seed = args.seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    config = apply_overrides(get_config(dataset_name), args)
    run_context = build_experiment_context(
        dataset_name=dataset_name,
        training_mode=training_mode,
        seed=seed,
        train_ratio=config.train_ratio,
        model_name=model_name,
        lr=config.lr,
        num_epoch=config.num_epoch,
    )

    logger, log_path = setup_experiment_logger(log_dir="logs", logger_name=f"{dataset_name}_{training_mode}_{seed}")
    logger.info(f"Device: {device}")
    logger.info(f"Dataset: {dataset_name}")
    logger.info(f"Training mode: {training_mode}")
    logger.info(f"Log file: {log_path}")
    logger.info(f"Results directory: {run_context['result_dir']}")
    logger.info(f"Data path: {getattr(config, 'data_path', 'N/A')}")
    logger.info(f"Sequence length: {config.seq_len}")
    logger.info(f"Batch size: {config.batch_size}")

    data_generator = get_data_generator(dataset_name)
    train_dl, val_dl, test_dl = data_generator(config, training_mode)
    run_context.update(
        {
            "training_mode": training_mode,
            "model_name": model_name,
            "seed": seed,
            "train_ratio": config.train_ratio,
            "lr": config.lr,
            "num_epoch": config.num_epoch,
            "seq_len": config.seq_len,
            "batch_size": config.batch_size,
            "data_path": getattr(config, "data_path", None),
            "feature_columns": getattr(config, "feature_columns", None),
            "train_split_ratio": getattr(config, "train_split_ratio", None),
            "val_split_ratio": getattr(config, "val_split_ratio", None),
            "split_mode": getattr(config, "split_mode", None),
            "test_set_mode": getattr(config, "test_set_mode", None),
            "window_stride": getattr(config, "window_stride", None),
            "window_label_strategy": getattr(config, "window_label_strategy", None),
            "in_channels": config.in_channels,
            "out_channels": config.out_channels,
        }
    )
    logger.info(f"DataLoader size | train={len(train_dl)} val={len(val_dl)} test={len(test_dl)}")
    logger.info(f"Model channels | in={config.in_channels} out={config.out_channels}")

    model = MFCANN(config.in_channels, config.out_channels, kernel_sizes=[9, 19, 29]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        weight_decay=3e-4,
    )

    if training_mode == "tl":
        logger.info("========== Running train-linear ==========")
    if training_mode == "sl":
        logger.info("========== Running self-supervised ==========")

    maybe_load_finetune_weights(model, training_mode, device, logger, load_from=args.load_from)

    start_time = time.time()
    Trainer(
        model,
        optimizer,
        train_dl,
        val_dl,
        test_dl,
        config,
        training_mode,
        device,
        run_context["experiment_log_dir"],
        logger=logger,
        result_json_path=run_context["result_json_path"],
        prediction_npz_path=run_context["prediction_npz_path"],
        run_context=run_context,
    )
    run_time = time.time() - start_time
    logger.info(f"Total runtime: {run_time:.2f} seconds")


if __name__ == "__main__":
    main()
