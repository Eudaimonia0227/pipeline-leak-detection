import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.models import LSTMBaseline, MFCANNBaseline, TransformerBaseline
from config_files import get_config
from core import build_experiment_context, setup_experiment_logger
from dataloader import get_data_generator
from pic.plot_results import plot_metrics
from trainer import Trainer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(description="Train LSTM/Transformer/MFCANN baselines with the project data split.")
    parser.add_argument("--baseline", required=True, choices=["lstm", "transformer", "mfcann"], help="Baseline model type")
    parser.add_argument("--dataset", default="small", help="Dataset registry name; use small for smalldenoise CSV folder")
    parser.add_argument("--mode", default="tl", choices=["tl"], help="Baselines are supervised classifiers")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed")
    parser.add_argument("--data-path", dest="data_path", default=None, help="Custom data path, e.g. ./Data/smalldenoise")
    parser.add_argument("--seq-len", dest="seq_len", type=int, default=None, help="Window length")
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--train-ratio", dest="train_ratio", type=float, default=None, help="Training split keep ratio")
    parser.add_argument("--epochs", dest="num_epoch", type=int, default=None, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--window-stride", dest="window_stride", type=int, default=None, help="CSV window stride")
    parser.add_argument("--hidden-size", type=int, default=64, help="LSTM hidden size")
    parser.add_argument("--lstm-layers", type=int, default=2, help="Number of LSTM layers")
    parser.add_argument("--bidirectional", action="store_true", help="Use bidirectional LSTM")
    parser.add_argument("--d-model", type=int, default=64, help="Transformer model dimension")
    parser.add_argument("--nhead", type=int, default=4, help="Transformer attention heads")
    parser.add_argument("--transformer-layers", type=int, default=2, help="Transformer encoder layers")
    parser.add_argument("--ffn-dim", type=int, default=128, help="Transformer feed-forward dimension")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout")
    parser.add_argument("--mfcann-filters", type=int, default=32, help="MFCANN filter count")
    parser.add_argument("--mfcann-kernels", default="9,19,39", help="Comma separated MFCANN kernel sizes")
    parser.add_argument("--mfcann-bottleneck", type=int, default=32, help="MFCANN bottleneck channels")
    parser.add_argument("--mfcann-intra", type=int, default=1, help="MFCANN intra-module reduction ratio")
    parser.add_argument("--mfcann-inter", type=int, default=4, help="MFCANN inter-module reduction ratio")
    parser.add_argument("--plot-out", default="pic/figures_baselines", help="Figure output root")
    parser.add_argument("--no-plot", action="store_true", help="Skip plotting after training")
    return parser.parse_args()


def apply_overrides(config, args):
    for field in ["data_path", "seq_len", "batch_size", "train_ratio", "num_epoch", "lr", "window_stride"]:
        value = getattr(args, field, None)
        if value is not None:
            setattr(config, field, value)
    return config


def build_model(args, config):
    if args.baseline == "lstm":
        return LSTMBaseline(
            in_channels=config.in_channels,
            out_channels=config.out_channels,
            hidden_size=args.hidden_size,
            num_layers=args.lstm_layers,
            dropout=args.dropout,
            bidirectional=args.bidirectional,
        )

    if args.baseline == "mfcann":
        kernel_sizes = [int(item.strip()) for item in args.mfcann_kernels.split(",") if item.strip()]
        if len(kernel_sizes) != 3:
            raise ValueError("--mfcann-kernels must contain exactly three integers, for example 9,19,39.")
        return MFCANNBaseline(
            in_channels=config.in_channels,
            out_channels=config.out_channels,
            intra_reduction_radio=args.mfcann_intra,
            inter_reduction_radio=args.mfcann_inter,
            n_filters=args.mfcann_filters,
            kernel_sizes=kernel_sizes,
            bottleneck_channels=args.mfcann_bottleneck,
            activation=torch.nn.ReLU(),
        )

    return TransformerBaseline(
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.transformer_layers,
        dim_feedforward=args.ffn_dim,
        dropout=args.dropout,
    )


def main():
    args = parse_args()
    dataset_name = args.dataset.lower()
    baseline_name = args.baseline.lower()
    training_mode = args.mode

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = apply_overrides(get_config(dataset_name), args)
    result_dataset_name = f"{dataset_name}_{baseline_name}"
    run_context = build_experiment_context(
        dataset_name=result_dataset_name,
        training_mode=training_mode,
        seed=args.seed,
        train_ratio=config.train_ratio,
        model_name=baseline_name,
        lr=config.lr,
        num_epoch=config.num_epoch,
        base_result_dir=os.path.join("results", "baselines"),
    )

    logger, log_path = setup_experiment_logger(
        log_dir="logs",
        logger_name=f"{result_dataset_name}_{training_mode}_{args.seed}",
    )
    logger.info(f"Device: {device}")
    logger.info(f"Dataset registry: {dataset_name}")
    logger.info(f"Baseline: {baseline_name}")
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
            "source_dataset_name": dataset_name,
            "training_mode": training_mode,
            "model_name": baseline_name,
            "baseline_name": baseline_name,
            "seed": args.seed,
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

    model = build_model(args, config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        weight_decay=3e-4,
    )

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
    logger.info(f"Total runtime: {time.time() - start_time:.2f} seconds")

    if not args.no_plot:
        output_paths = plot_metrics(
            run_context["result_json_path"],
            run_context["prediction_npz_path"],
            args.plot_out,
            "non-leak,leak",
            positive_class=1,
        )
        logger.info("Saved baseline figures:")
        for path in output_paths:
            logger.info(f"  {path}")


if __name__ == "__main__":
    main()
