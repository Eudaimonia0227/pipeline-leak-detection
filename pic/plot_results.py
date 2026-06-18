import argparse
import json
import os
import re
from datetime import datetime
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from sklearn.manifold import TSNE
from sklearn.metrics import auc, confusion_matrix, precision_recall_fscore_support, roc_curve


CURVE_SPECS = [
    ("train_loss", "val_loss", "Loss", "loss"),
    ("train_acc", "val_acc", "Accuracy", "accuracy"),
    ("train_f1", "val_f1", "F1", "f1"),
]


def load_metrics(result_json_path: str) -> Dict:
    with open(result_json_path, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_series(history: List[Dict], key: str) -> List[float]:
    return [float(item[key]) for item in history if key in item]


def load_predictions(prediction_npz_path: str):
    data = np.load(prediction_npz_path)
    y_true = data["y_true"] if "y_true" in data.files else data["trgs"]
    y_pred = data["y_pred"] if "y_pred" in data.files else data["outs"]
    probs = data["probs"] if "probs" in data.files else None
    prob_leak = data["prob_leak"] if "prob_leak" in data.files else None
    prob_normal = data["prob_normal"] if "prob_normal" in data.files else None
    features = data["features"] if "features" in data.files else None
    inputs = data["inputs"] if "inputs" in data.files else None
    metadata = {
        "source_file": data["window_source_file"] if "window_source_file" in data.files else np.array([]),
        "start_idx": data["window_start_idx"] if "window_start_idx" in data.files else np.array([], dtype=np.int64),
        "end_idx": data["window_end_idx"] if "window_end_idx" in data.files else np.array([], dtype=np.int64),
        "start_time": data["window_start_time"] if "window_start_time" in data.files else np.array([]),
        "end_time": data["window_end_time"] if "window_end_time" in data.files else np.array([]),
    }
    if probs is not None and getattr(probs, "ndim", 0) == 1:
        if prob_leak is not None and prob_normal is not None and len(prob_leak) == len(prob_normal):
            probs = np.column_stack([prob_normal, prob_leak])
        elif probs.size % 2 == 0:
            probs = probs.reshape(-1, 2)
        else:
            probs = probs.reshape(-1, 1)

    return y_true.astype(int), y_pred.astype(int), probs, features, inputs, metadata


def align_prediction_payload(y_true, y_pred, probs, features, inputs, metadata):
    lengths = [len(y_true), len(y_pred)]
    if probs is not None and getattr(probs, "size", 0) > 0:
        lengths.append(len(probs))
    if features is not None and getattr(features, "size", 0) > 0:
        lengths.append(len(features))
    if inputs is not None and getattr(inputs, "size", 0) > 0:
        lengths.append(len(inputs))
    for value in metadata.values():
        if len(value) > 0:
            lengths.append(len(value))

    target_len = min(lengths) if lengths else 0

    y_true = y_true[:target_len]
    y_pred = y_pred[:target_len]
    if probs is not None and getattr(probs, "size", 0) > 0:
        probs = probs[:target_len]
    if features is not None and getattr(features, "size", 0) > 0:
        features = features[:target_len]
    if inputs is not None and getattr(inputs, "size", 0) > 0:
        inputs = inputs[:target_len]
    metadata = {key: value[:target_len] for key, value in metadata.items()}
    return y_true, y_pred, probs, features, inputs, metadata


def parse_class_names(raw: str, expected_num_classes: int):
    names = [item.strip() for item in raw.split(",") if item.strip()]
    if len(names) == expected_num_classes:
        return names
    return [f"class_{i}" for i in range(expected_num_classes)]


def resolve_dataset_name(payload: Dict) -> str:
    run_context = payload.get("run_context", {})
    if "dataset_name" in run_context and str(run_context["dataset_name"]).strip():
        return str(run_context["dataset_name"]).strip()

    run_tag = str(run_context.get("run_tag", "")).strip()
    if "ds-" in run_tag:
        part = run_tag.split("ds-", 1)[1]
        return part.split("__", 1)[0]
    return "dataset"


def resolve_run_timestamp(payload: Dict) -> str:
    run_context = payload.get("run_context", {})
    timestamp = str(run_context.get("run_timestamp", "")).strip()
    if timestamp:
        return timestamp

    folder_name = str(run_context.get("result_folder_name", "")).strip()
    match = re.search(r"(\d{8}_\d{6})$", folder_name)
    if match:
        return match.group(1)

    return datetime.now().strftime("%Y%m%d_%H%M%S")


def resolve_experiment_name(payload: Dict) -> str:
    run_context = payload.get("run_context", {})
    dataset = str(run_context.get("dataset_name", "")).strip()
    run_tag = str(run_context.get("run_tag", "")).strip()

    mode = str(run_context.get("training_mode", "")).strip()
    model = str(run_context.get("model_name", "")).strip()
    seed = str(run_context.get("seed", "")).strip()
    train_ratio = str(run_context.get("train_ratio", "")).strip()

    if not dataset and "ds-" in run_tag:
        dataset = run_tag.split("ds-", 1)[1].split("__", 1)[0]
    if not mode and "__mode-" in run_tag:
        mode = run_tag.split("__mode-", 1)[1].split("__", 1)[0]
    if not model and "__model-" in run_tag:
        model = run_tag.split("__model-", 1)[1].split("__", 1)[0]
    if not seed and "__seed-" in run_tag:
        seed = run_tag.split("__seed-", 1)[1].split("__", 1)[0]
    if not train_ratio and "__tr-" in run_tag:
        train_ratio = run_tag.split("__tr-", 1)[1].split("__", 1)[0]

    if not all([dataset, mode, model, seed, train_ratio]):
        return run_tag or "experiment"

    return f"{dataset}_{mode}_{model}_{seed}_{train_ratio}"


def resolve_feature_names(payload: Dict, num_channels: int) -> List[str]:
    run_context = payload.get("run_context", {})
    feature_columns = run_context.get("feature_columns")
    if isinstance(feature_columns, list) and len(feature_columns) == num_channels:
        return [str(item) for item in feature_columns]
    return [f"channel_{i}" for i in range(num_channels)]


def build_plot_output_dir(base_output_dir: str, dataset_name: str, run_timestamp: str) -> str:
    folder = f"{dataset_name}_{run_timestamp}"
    full_output_dir = os.path.join(base_output_dir, folder)
    os.makedirs(full_output_dir, exist_ok=True)
    return full_output_dir


def plot_training_curves(history: List[Dict], run_name: str, output_dir: str):
    epochs = [item.get("epoch", idx + 1) for idx, item in enumerate(history)]
    output_paths = []

    for train_key, val_key, title, suffix in CURVE_SPECS:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, extract_series(history, train_key), label=train_key, linewidth=2)
        ax.plot(epochs, extract_series(history, val_key), label=val_key, linewidth=2)
        ax.set_title(f"{title} Curve - {run_name}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.grid(alpha=0.3)
        ax.legend()

        output_path = os.path.join(output_dir, f"{run_name}_{suffix}_curve.png")
        fig.tight_layout()
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
        output_paths.append(output_path)

    return output_paths


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], run_name: str, output_dir: str):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_title(f"Confusion Matrix - {run_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=20)
    ax.set_yticklabels(class_names)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

    output_path = os.path.join(output_dir, f"{run_name}_confusion_matrix.png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_class_prf(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], run_name: str, output_dir: str):
    labels = list(range(len(class_names)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )

    x = np.arange(len(class_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, precision, width=width, label="Precision")
    ax.bar(x, recall, width=width, label="Recall")
    ax.bar(x + width, f1, width=width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Per-Class Precision/Recall/F1 - {run_name}")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    output_path = os.path.join(output_dir, f"{run_name}_per_class_prf.png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_roc(y_true: np.ndarray, probs: np.ndarray, class_names: List[str], run_name: str, output_dir: str):
    if probs is None or probs.size == 0:
        raise ValueError("Predictions file does not contain `probs`, cannot draw ROC curve.")

    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)

    num_classes = len(class_names)
    fig, ax = plt.subplots(figsize=(7, 6))

    if num_classes == 2:
        pos_idx = 1 if probs.shape[1] > 1 else 0
        fpr, tpr, _ = roc_curve(y_true, probs[:, pos_idx], pos_label=1)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2, label=f"ROC (AUC={roc_auc:.4f})")
    else:
        for cls in range(num_classes):
            bin_true = (y_true == cls).astype(int)
            fpr, tpr, _ = roc_curve(bin_true, probs[:, cls])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, linewidth=2, label=f"{class_names[cls]} (AUC={roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve - {run_name}")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    output_path = os.path.join(output_dir, f"{run_name}_roc_curve.png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_tsne(features: np.ndarray, y_true: np.ndarray, class_names: List[str], run_name: str, output_dir: str, sample_cap: int = 3000):
    if features is None or features.size == 0:
        raise ValueError("Predictions file does not contain `features`, cannot draw t-SNE.")

    x = np.asarray(features)
    y = np.asarray(y_true)
    if x.ndim == 1:
        if len(y) > 0 and x.size % len(y) == 0:
            x = x.reshape(len(y), -1)
        else:
            x = x.reshape(-1, 1)
    elif x.ndim > 2:
        x = x.reshape(x.shape[0], -1)

    if x.shape[0] != len(y):
        target_len = min(x.shape[0], len(y))
        x = x[:target_len]
        y = y[:target_len]

    if x.shape[0] > sample_cap:
        idx = np.random.RandomState(2025).choice(x.shape[0], size=sample_cap, replace=False)
        x = x[idx]
        y = y[idx]

    if x.shape[0] < 3 or x.shape[1] < 2:
        raise ValueError("Not enough feature dimensions for t-SNE.")

    emb = TSNE(n_components=2, random_state=2025, init="pca", learning_rate="auto").fit_transform(x)

    fig, ax = plt.subplots(figsize=(8, 6))
    for cls in range(len(class_names)):
        mask = y == cls
        ax.scatter(emb[mask, 0], emb[mask, 1], s=12, alpha=0.75, label=class_names[cls])

    ax.set_title(f"t-SNE Feature Projection - {run_name}")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(alpha=0.2)
    ax.legend()

    output_path = os.path.join(output_dir, f"{run_name}_tsne.png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def reconstruct_continuous_series(inputs: np.ndarray, metadata: Dict[str, np.ndarray]):
    if inputs is None or inputs.size == 0:
        raise ValueError("Predictions file does not contain `inputs`, cannot reconstruct continuous series.")

    num_windows, num_channels, seq_len = inputs.shape
    source_files = metadata.get("source_file", np.asarray([""] * num_windows)).astype(str)
    start_indices = metadata.get("start_idx", np.arange(num_windows, dtype=np.int64) * seq_len).astype(np.int64)
    end_indices = metadata.get("end_idx", start_indices + seq_len - 1).astype(np.int64)

    unique_sources = []
    for source in source_files.tolist():
        if source not in unique_sources:
            unique_sources.append(source)

    x_axis = []
    channel_series = [[] for _ in range(num_channels)]
    true_spans = []
    pred_spans = []
    source_boundaries = []
    x_cursor = 0

    for source in unique_sources:
        source_mask = source_files == source
        source_inputs = inputs[source_mask]
        source_start = start_indices[source_mask]
        source_end = end_indices[source_mask]
        order = np.argsort(source_start)
        source_inputs = source_inputs[order]
        source_start = source_start[order]
        source_end = source_end[order]

        current_start = int(source_start[0])
        current_end = int(source_end.max())
        total_length = current_end - current_start + 1
        source_canvas = np.full((num_channels, total_length), np.nan, dtype=np.float32)

        for window, window_start, window_end in zip(source_inputs, source_start, source_end):
            left = int(window_start - current_start)
            right = int(window_end - current_start + 1)
            source_canvas[:, left:right] = window[:, : right - left]

        source_x = np.arange(x_cursor, x_cursor + total_length, dtype=np.float32)
        x_axis.extend(source_x.tolist())
        for channel_idx in range(num_channels):
            channel_series[channel_idx].extend(source_canvas[channel_idx].tolist())

        source_boundaries.append((x_cursor, x_cursor + total_length - 1, source))
        x_cursor += total_length

    return np.asarray(x_axis, dtype=np.float32), [np.asarray(series, dtype=np.float32) for series in channel_series], source_boundaries


def plot_prediction_timeline(
    inputs: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    feature_names: List[str],
    run_name: str,
    output_dir: str,
    metadata: Dict[str, np.ndarray],
    positive_class: int = 1,
):
    if inputs is None or inputs.size == 0:
        raise ValueError("Predictions file does not contain `inputs`, cannot draw prediction timeline.")

    if inputs.ndim != 3:
        raise ValueError(f"`inputs` is expected to be [N, C, L], but got shape {inputs.shape}.")

    source_files = metadata.get("source_file", np.asarray([""] * len(y_true))).astype(str)
    start_indices = metadata.get("start_idx", np.arange(len(y_true), dtype=np.int64) * inputs.shape[2]).astype(np.int64)
    end_indices = metadata.get("end_idx", start_indices + inputs.shape[2] - 1).astype(np.int64)
    x_axis, channel_series, source_boundaries = reconstruct_continuous_series(inputs, metadata)
    num_channels = inputs.shape[1]
    height_ratios = [4] * num_channels + [1, 1]
    fig, axes = plt.subplots(
        num_channels + 2,
        1,
        figsize=(18, max(8, 2.4 * num_channels + 2)),
        sharex=True,
        gridspec_kw={"height_ratios": height_ratios},
    )

    signal_axes = axes[:num_channels]
    true_axis = axes[-2]
    pred_axis = axes[-1]

    true_color = "#ef4444"
    pred_color = "#3b82f6"

    if len(source_files) > 1:
        unique_sources = []
        for source in source_files.tolist():
            if source not in unique_sources:
                unique_sources.append(source)
        source_offsets = {}
        for start, _, source in source_boundaries:
            source_offsets[source] = start
    else:
        source_offsets = {source_files[0] if len(source_files) else "": 0}

    for sample_idx in range(len(y_true)):
        start = int(start_indices[sample_idx] + source_offsets.get(source_files[sample_idx], 0))
        end = int(end_indices[sample_idx] + source_offsets.get(source_files[sample_idx], 0))
        if y_true[sample_idx] == positive_class:
            for ax in signal_axes:
                ax.axvspan(start, end, color=true_color, alpha=0.12, linewidth=0)
            true_axis.axvspan(start, end, color=true_color, alpha=0.8, linewidth=0)
        if y_pred[sample_idx] == positive_class:
            for ax in signal_axes:
                ax.axvspan(start, end, color=pred_color, alpha=0.08, linewidth=0)
            pred_axis.axvspan(start, end, color=pred_color, alpha=0.8, linewidth=0)

    for channel_idx, ax in enumerate(signal_axes):
        ax.plot(x_axis, channel_series[channel_idx], linewidth=1.1, color="#111827")
        ax.set_ylabel(feature_names[channel_idx])
        ax.grid(alpha=0.25)

    for boundary_start, boundary_end, source_name in source_boundaries:
        if source_name:
            signal_axes[0].text(boundary_start, signal_axes[0].get_ylim()[1], source_name, fontsize=9, va="bottom")

    for indicator_ax, label, color in [
        (true_axis, f"True = {class_names[positive_class] if positive_class < len(class_names) else positive_class}", true_color),
        (pred_axis, f"Pred = {class_names[positive_class] if positive_class < len(class_names) else positive_class}", pred_color),
    ]:
        indicator_ax.set_ylim(0, 1)
        indicator_ax.set_yticks([])
        indicator_ax.set_ylabel(label, rotation=0, labelpad=55, va="center", color=color)
        indicator_ax.grid(False)

    signal_axes[0].set_title(f"Test Prediction Timeline - {run_name}")
    pred_axis.set_xlabel("Original sequence index")

    legend_handles = [
        Patch(facecolor=true_color, alpha=0.22, label="True leak background"),
        Patch(facecolor=pred_color, alpha=0.18, label="Predicted leak background"),
    ]
    signal_axes[0].legend(handles=legend_handles, loc="upper right")

    output_path = os.path.join(output_dir, f"{run_name}_prediction_timeline.png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_metrics(result_json_path: str, prediction_npz_path: str, output_dir: str, class_names_raw: str, positive_class: int = 1):
    payload = load_metrics(result_json_path)
    history = payload.get("history", [])
    if not history:
        raise ValueError("Metrics file does not contain `history`, cannot draw figures.")

    y_true, y_pred, probs, features, inputs, metadata = load_predictions(prediction_npz_path)
    y_true, y_pred, probs, features, inputs, metadata = align_prediction_payload(
        y_true, y_pred, probs, features, inputs, metadata
    )
    num_classes = int(max(y_true.max(), y_pred.max()) + 1)
    class_names = parse_class_names(class_names_raw, num_classes)
    feature_names = resolve_feature_names(payload, inputs.shape[1]) if inputs is not None and inputs.size > 0 else []

    dataset_name = resolve_dataset_name(payload)
    run_timestamp = resolve_run_timestamp(payload)
    output_dir = build_plot_output_dir(output_dir, dataset_name, run_timestamp)
    run_name = resolve_experiment_name(payload)

    output_paths = []
    output_paths.extend(plot_training_curves(history, run_name, output_dir))
    output_paths.append(plot_confusion(y_true, y_pred, class_names, run_name, output_dir))
    output_paths.append(plot_class_prf(y_true, y_pred, class_names, run_name, output_dir))
    output_paths.append(plot_roc(y_true, probs, class_names, run_name, output_dir))
    output_paths.append(plot_tsne(features, y_true, class_names, run_name, output_dir))

    if inputs is not None and inputs.size > 0:
        output_paths.append(
            plot_prediction_timeline(
                inputs=inputs,
                y_true=y_true,
                y_pred=y_pred,
                class_names=class_names,
                feature_names=feature_names,
                run_name=run_name,
                output_dir=output_dir,
                metadata=metadata,
                positive_class=positive_class,
            )
        )

    return output_paths


def main():
    parser = argparse.ArgumentParser(description="Plot experiment figures from metrics JSON and prediction NPZ.")
    parser.add_argument("--result", required=True, help="Path to results metrics.json")
    parser.add_argument(
        "--pred",
        default=None,
        help="Path to predictions npz (default: sibling predictions.npz beside metrics.json)",
    )
    parser.add_argument("--out", default="pic/figures", help="Output figure directory")
    parser.add_argument(
        "--class-names",
        default="non-leak,leak",
        help="Comma separated class names matching label id order",
    )
    parser.add_argument(
        "--positive-class",
        type=int,
        default=1,
        help="Class id treated as leak when drawing the prediction timeline",
    )
    args = parser.parse_args()

    pred_path = args.pred
    if pred_path is None:
        pred_path = os.path.join(os.path.dirname(args.result), "predictions.npz")

    output_paths = plot_metrics(args.result, pred_path, args.out, args.class_names, positive_class=args.positive_class)
    print(f"Plot directory: {os.path.dirname(output_paths[0])}")
    for path in output_paths:
        print(f"Figure saved to: {path}")


if __name__ == "__main__":
    main()
