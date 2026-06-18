import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def ensure_output_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def load_fusion_csv(path):
    df = pd.read_csv(path)
    required = {"label", "prob_mech", "prob_smart", "prob_fused", "conflict", "pred_fused"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in fusion csv: {missing}")
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
    return df


def x_axis(df):
    if "time" in df.columns and df["time"].notna().any():
        return df["time"]
    return np.arange(len(df))


def plot_probability_overview(df, output_dir):
    x = x_axis(df)
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(x, df["prob_mech"], label="Mechanism probability", linewidth=1.4, alpha=0.85)
    if "prob_flow" in df.columns:
        ax.plot(x, df["prob_flow"], label="Flow STA/LTA probability", linewidth=1.4, alpha=0.85, color="#2ca02c")
    ax.plot(x, df["prob_smart"], label="Smart probability", linewidth=1.4, alpha=0.85)
    ax.plot(x, df["prob_fused"], label="D-S fused probability", linewidth=2.0, color="#d62728")
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1.0, label="Decision threshold")
    ax.fill_between(x, 0, 1, where=df["label"].astype(int).to_numpy() == 1, color="green", alpha=0.12, label="True leak")
    ax.set_ylim(0, 1.02)
    ax.set_title("Fusion Probability Overview")
    ax.set_xlabel("Time" if "time" in df.columns else "Sample")
    ax.set_ylabel("Leak probability")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.autofmt_xdate()
    output_path = os.path.join(output_dir, "fusion_probability_overview.png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_fused_probability(df, output_dir):
    x = x_axis(df)
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(x, df["prob_fused"], color="#d62728", linewidth=1.8, label="D-S fused probability")
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1.0, label="Decision threshold")
    ax.fill_between(x, 0, 1, where=df["label"].astype(int).to_numpy() == 1, color="green", alpha=0.14, label="True leak")
    ax.set_ylim(0, 1.02)
    ax.set_title("Final Leak Probability")
    ax.set_xlabel("Time" if "time" in df.columns else "Sample")
    ax.set_ylabel("Fused leak probability")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.autofmt_xdate()
    output_path = os.path.join(output_dir, "fusion_final_probability.png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_conflict(df, output_dir):
    x = x_axis(df)
    fig, ax = plt.subplots(figsize=(16, 4.8))
    ax.plot(x, df["conflict"], color="#9467bd", linewidth=1.5, label="D-S conflict")
    ax.fill_between(x, 0, 1, where=df["label"].astype(int).to_numpy() == 1, color="green", alpha=0.12, label="True leak")
    ax.set_ylim(0, 1.02)
    ax.set_title("Fusion Conflict")
    ax.set_xlabel("Time" if "time" in df.columns else "Sample")
    ax.set_ylabel("Conflict")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.autofmt_xdate()
    output_path = os.path.join(output_dir, "fusion_conflict.png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_confusion(df, output_dir):
    y_true = df["label"].astype(int).to_numpy()
    y_pred = df["pred_fused"].astype(int).to_numpy()
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.8, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_title("Fusion Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["normal", "leak"])
    ax.set_yticklabels(["normal", "leak"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    output_path = os.path.join(output_dir, "fusion_confusion_matrix.png")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def find_spans(mask):
    spans = []
    start = None
    for idx, value in enumerate(mask):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            spans.append((start, idx - 1))
            start = None
    if start is not None:
        spans.append((start, len(mask) - 1))
    return spans


def plot_mechanism_style_fusion(df, output_dir):
    x = x_axis(df)
    y_true = df["label"].astype(int).to_numpy()
    y_pred = df["pred_fused"].astype(int).to_numpy()
    true_spans = find_spans(y_true == 1)
    pred_spans = find_spans(y_pred == 1)

    fig, axes = plt.subplots(2, 1, figsize=(18, 8), sharex=True)

    axes[0].plot(x, df["pressure1"], color="#1f77b4", linewidth=1.0, alpha=0.85, label="pressure1")
    axes[0].plot(x, df["pressure2"], color="#ff7f0e", linewidth=1.0, alpha=0.85, label="pressure2")
    for start, end in true_spans:
        axes[0].axvspan(x.iloc[start] if hasattr(x, "iloc") else x[start],
                        x.iloc[end] if hasattr(x, "iloc") else x[end],
                        color="green", alpha=0.22)
    axes[0].set_title("Fusion Model - Ground Truth Leak Regions (green)")
    axes[0].set_ylabel("Pressure")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.2)

    axes[1].plot(x, df["prob_mech"], color="#1f77b4", linewidth=1.0, alpha=0.85, label="prob_mech")
    if "prob_flow" in df.columns:
        axes[1].plot(x, df["prob_flow"], color="#2ca02c", linewidth=1.0, alpha=0.85, label="prob_flow")
    axes[1].plot(x, df["prob_smart"], color="#ff7f0e", linewidth=1.0, alpha=0.85, label="prob_smart")
    axes[1].plot(x, df["prob_fused"], color="#d62728", linewidth=1.4, alpha=0.95, label="prob_fused")
    axes[1].axhline(y=0.5, color="black", linestyle="--", linewidth=1.0, label="decision threshold")
    for start, end in pred_spans:
        axes[1].axvspan(x.iloc[start] if hasattr(x, "iloc") else x[start],
                        x.iloc[end] if hasattr(x, "iloc") else x[end],
                        color="red", alpha=0.20)
    axes[1].set_title("Fusion Model - Predicted Leak Regions (red)")
    axes[1].set_ylabel("Leak Probability")
    axes[1].set_xlabel("Time" if "time" in df.columns else "Sample")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.2)

    fig.tight_layout()
    output_path = os.path.join(output_dir, "fusion_mechanism_style.png")
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_single_model_result(df, prob_col, pred_col, title_prefix, line_label, line_color, output_name, output_dir):
    x = x_axis(df)
    y_true = df["label"].astype(int).to_numpy()
    y_pred = (df[prob_col].astype(float).to_numpy() >= 0.5).astype(int)
    if pred_col in df.columns:
        y_pred = df[pred_col].astype(int).to_numpy()
    true_spans = find_spans(y_true == 1)
    pred_spans = find_spans(y_pred == 1)

    fig, axes = plt.subplots(2, 1, figsize=(18, 8), sharex=True)

    axes[0].plot(x, df["pressure1"], color="#1f77b4", linewidth=1.0, alpha=0.85, label="pressure1")
    axes[0].plot(x, df["pressure2"], color="#ff7f0e", linewidth=1.0, alpha=0.85, label="pressure2")
    for start, end in true_spans:
        axes[0].axvspan(
            x.iloc[start] if hasattr(x, "iloc") else x[start],
            x.iloc[end] if hasattr(x, "iloc") else x[end],
            color="green",
            alpha=0.22,
        )
    axes[0].set_title(f"{title_prefix} - Ground Truth Leak Regions (green)")
    axes[0].set_ylabel("Pressure")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.2)

    axes[1].plot(x, df[prob_col], color=line_color, linewidth=1.4, alpha=0.9, label=line_label)
    axes[1].axhline(y=0.5, color="black", linestyle="--", linewidth=1.0, label="decision threshold")
    for start, end in pred_spans:
        axes[1].axvspan(
            x.iloc[start] if hasattr(x, "iloc") else x[start],
            x.iloc[end] if hasattr(x, "iloc") else x[end],
            color="red",
            alpha=0.20,
        )
    axes[1].set_title(f"{title_prefix} - Predicted Leak Regions (red)")
    axes[1].set_ylabel("Leak Probability")
    axes[1].set_xlabel("Time" if "time" in df.columns else "Sample")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.2)

    fig.tight_layout()
    output_path = os.path.join(output_dir, output_name)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_summary(df, metrics_path, output_dir):
    summary = {}
    if metrics_path and os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as file:
            summary.update(json.load(file))
    summary.update(
        {
            "num_samples": int(len(df)),
            "mean_prob_mech": float(df["prob_mech"].mean()),
            "mean_prob_smart": float(df["prob_smart"].mean()),
            "mean_prob_fused": float(df["prob_fused"].mean()),
            "mean_conflict": float(df["conflict"].mean()),
        }
    )
    if "prob_flow" in df.columns:
        summary["mean_prob_flow"] = float(df["prob_flow"].mean())
    output_path = os.path.join(output_dir, "fusion_plot_summary.json")
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Plot D-S fusion results.")
    parser.add_argument("--fusion-csv", default="./results/fusion/ds_fusion_results.csv")
    parser.add_argument("--metrics", default="./results/fusion/ds_fusion_metrics.json")
    parser.add_argument("--out", default="./pic/fusion_figures")
    args = parser.parse_args()

    df = load_fusion_csv(args.fusion_csv)
    output_dir = ensure_output_dir(args.out)
    paths = [
        plot_single_model_result(
            df,
            prob_col="prob_smart",
            pred_col="pred_smart",
            title_prefix="Smart Model",
            line_label="prob_smart",
            line_color="#ff7f0e",
            output_name="smart_model_result.png",
            output_dir=output_dir,
        ),
        plot_single_model_result(
            df,
            prob_col="prob_mech",
            pred_col="pred_mech",
            title_prefix="Mechanism Model",
            line_label="prob_mech",
            line_color="#1f77b4",
            output_name="mechanism_model_result.png",
            output_dir=output_dir,
        ),
    ]
    if "prob_flow" in df.columns:
        paths.append(
            plot_single_model_result(
                df,
                prob_col="prob_flow",
                pred_col="pred_flow",
                title_prefix="Flow STA/LTA Model",
                line_label="prob_flow",
                line_color="#2ca02c",
                output_name="flow_model_result.png",
                output_dir=output_dir,
            )
        )
    paths += [
        plot_single_model_result(
            df,
            prob_col="prob_fused",
            pred_col="pred_fused",
            title_prefix="Fusion Model",
            line_label="prob_fused",
            line_color="#d62728",
            output_name="fusion_model_result.png",
            output_dir=output_dir,
        ),
        plot_probability_overview(df, output_dir),
        plot_fused_probability(df, output_dir),
        plot_conflict(df, output_dir),
        plot_confusion(df, output_dir),
        plot_mechanism_style_fusion(df, output_dir),
        save_summary(df, args.metrics, output_dir),
    ]
    print("Fusion plot directory:", output_dir)
    for path in paths:
        print("Saved:", path)


if __name__ == "__main__":
    main()
