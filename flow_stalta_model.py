import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

PROB_EPS = 1e-6


def parse_args():
    parser = argparse.ArgumentParser(description="Flow STA/LTA mechanism model.")
    parser.add_argument("--input_path", default="./Data/smalldenoise/test.csv")
    parser.add_argument("--output_dir", default="./results/flow_stalta_model")
    parser.add_argument("--time_col", default="time")
    parser.add_argument("--flow1_col", default="flow1")
    parser.add_argument("--flow2_col", default="flow2")
    parser.add_argument("--label_col", default="label")
    parser.add_argument("--sta_window", type=int, default=20)
    parser.add_argument("--lta_window", type=int, default=200)
    parser.add_argument("--smooth_window", type=int, default=25)
    parser.add_argument(
        "--score_mode",
        choices=["signed_residual", "abs_residual", "loss_ratio"],
        default="signed_residual",
        help="Base flow signal for STA/LTA.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Manual threshold. If omitted, tune threshold by labels for best F1.",
    )
    parser.add_argument(
        "--threshold_mode",
        choices=["best_f1", "normal_quantile"],
        default="best_f1",
    )
    parser.add_argument("--normal_quantile", type=float, default=0.95)
    return parser.parse_args()


def load_data(args):
    df = pd.read_csv(args.input_path)
    required = [args.time_col, args.flow1_col, args.flow2_col, args.label_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError("Missing required columns: {}".format(", ".join(missing)))

    df = df[required].copy()
    df.columns = ["time", "flow1", "flow2", "label"]
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["flow1"] = pd.to_numeric(df["flow1"], errors="coerce")
    df["flow2"] = pd.to_numeric(df["flow2"], errors="coerce")
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    df.dropna(subset=["time", "flow1", "flow2"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def tune_threshold(score, labels, valid_mask, threshold_mode, normal_quantile):
    score = np.asarray(score, dtype=float)
    labels = np.asarray(labels, dtype=int)
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(score)
    score_valid = score[valid]
    label_valid = labels[valid]
    if score_valid.size == 0:
        return 0.0

    if threshold_mode == "normal_quantile" or np.unique(label_valid).size < 2:
        normal_scores = score_valid[label_valid == 0]
        if normal_scores.size == 0:
            normal_scores = score_valid
        return float(np.nanquantile(normal_scores, normal_quantile))

    candidates = np.unique(np.nanquantile(score_valid, np.linspace(0.01, 0.99, 400)))
    best_threshold = float(candidates[0])
    best_f1 = -1.0
    for threshold in candidates:
        pred = (score_valid >= threshold).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(
            label_valid, pred, average="binary", zero_division=0
        )
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)
    return best_threshold


def calibrate_probability(score, labels, valid_mask):
    score = np.asarray(score, dtype=float)
    labels = np.asarray(labels, dtype=int)
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(score)
    safe_score = score.copy()
    if valid.sum() == 0:
        return np.full_like(score, 0.5, dtype=float)

    safe_score[~np.isfinite(safe_score)] = float(np.nanmin(score[valid]))
    if valid.sum() < 8 or np.unique(labels[valid]).size < 2:
        lo = float(np.nanpercentile(score[valid], 5))
        hi = float(np.nanpercentile(score[valid], 95))
        if np.isclose(lo, hi):
            return np.full_like(score, 0.5, dtype=float)
        return np.clip((safe_score - lo) / (hi - lo), PROB_EPS, 1.0 - PROB_EPS)

    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(score[valid], labels[valid].astype(float))
    return np.clip(calibrator.predict(safe_score), PROB_EPS, 1.0 - PROB_EPS)


def build_model(df, args):
    if args.sta_window <= 0 or args.lta_window <= 0 or args.smooth_window <= 0:
        raise ValueError("Window sizes must be positive.")
    if args.sta_window >= args.lta_window:
        raise ValueError("sta_window must be smaller than lta_window.")

    result = df.copy()
    result["flow_residual"] = result["flow1"] - result["flow2"]
    result["flow_residual_abs"] = result["flow_residual"].abs()
    result["flow_loss_ratio"] = result["flow_residual"] / np.maximum(np.abs(result["flow1"]), 1e-9)

    if args.score_mode == "signed_residual":
        base = result["flow_residual"]
        base_name = "flow_residual"
    elif args.score_mode == "abs_residual":
        base = result["flow_residual_abs"]
        base_name = "flow_residual_abs"
    else:
        base = result["flow_loss_ratio"]
        base_name = "flow_loss_ratio"

    result["base_signal"] = base
    result["flow_sta"] = base.rolling(args.sta_window, min_periods=args.sta_window).mean()
    result["flow_lta"] = base.rolling(args.lta_window, min_periods=args.lta_window).mean()
    result["score_flow_stalta"] = result["flow_sta"] - result["flow_lta"]
    result["score_flow_stalta_smooth"] = result["score_flow_stalta"].rolling(
        args.smooth_window, min_periods=1
    ).mean()

    valid_mask = result.index >= args.lta_window
    score = result["score_flow_stalta_smooth"].to_numpy(dtype=float)
    labels = result["label"].to_numpy(dtype=int)

    threshold = args.threshold
    if threshold is None:
        threshold = tune_threshold(
            score,
            labels,
            valid_mask,
            threshold_mode=args.threshold_mode,
            normal_quantile=args.normal_quantile,
        )

    result["prob_flow_stalta"] = calibrate_probability(score, labels, valid_mask)
    result["pred_flow_stalta"] = (result["score_flow_stalta_smooth"] >= threshold).astype(int)
    result.loc[~valid_mask, "pred_flow_stalta"] = 0
    result["valid_flow_stalta"] = valid_mask.astype(int)
    return result, float(threshold), base_name


def evaluate(result):
    valid = result["valid_flow_stalta"].astype(bool).to_numpy()
    y_true = result.loc[valid, "label"].to_numpy(dtype=int)
    y_pred = result.loc[valid, "pred_flow_stalta"].to_numpy(dtype=int)
    score = result.loc[valid, "score_flow_stalta_smooth"].to_numpy(dtype=float)

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    finite = np.isfinite(score)
    if finite.sum() and np.unique(y_true[finite]).size == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true[finite], score[finite]))
        metrics["average_precision"] = float(average_precision_score(y_true[finite], score[finite]))

    print("------- Flow STA/LTA Model Evaluation -------")
    print(classification_report(y_true, y_pred, target_names=["normal(0)", "leak(1)"], zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
    print("TN: {}".format(tn))
    print("FP: {}".format(fp))
    print("FN: {}".format(fn))
    print("TP: {}".format(tp))
    print("Accuracy : {:.4f}".format(accuracy))
    print("Precision: {:.4f}".format(precision))
    print("Recall   : {:.4f}".format(recall))
    print("F1-score : {:.4f}".format(f1))
    return metrics


def save_outputs(result, metrics, threshold, base_name, args):
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "flow_stalta_detection_results.csv")
    metrics_path = os.path.join(args.output_dir, "flow_stalta_metrics.json")

    cols = [
        "time",
        "flow1",
        "flow2",
        "label",
        "flow_residual",
        "flow_residual_abs",
        "flow_loss_ratio",
        "base_signal",
        "flow_sta",
        "flow_lta",
        "score_flow_stalta",
        "score_flow_stalta_smooth",
        "prob_flow_stalta",
        "pred_flow_stalta",
        "valid_flow_stalta",
    ]
    result[cols].to_csv(csv_path, index=False, encoding="utf-8-sig")

    payload = dict(metrics)
    payload.update(
        {
            "threshold": float(threshold),
            "sta_window": int(args.sta_window),
            "lta_window": int(args.lta_window),
            "smooth_window": int(args.smooth_window),
            "score_mode": args.score_mode,
            "base_signal": base_name,
            "principle": "Apply STA/LTA to the flow-balance signal. Leakage is detected when the short-term flow imbalance rises above the long-term baseline.",
            "score_definition": "score_flow_stalta_smooth = rolling_mean(STA(base_signal) - LTA(base_signal), smooth_window)",
        }
    )
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return csv_path, metrics_path


def plot_results(result, threshold, args):
    os.makedirs(args.output_dir, exist_ok=True)
    x = np.arange(len(result))
    leak_mask = result["label"].to_numpy(dtype=bool)
    pred_mask = result["pred_flow_stalta"].to_numpy(dtype=bool)

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(14, 8.5),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.4, 1.2, 0.9]},
    )

    axes[0].plot(x, result["flow1"], color="#2E86AB", linewidth=0.9, label="flow1")
    axes[0].plot(x, result["flow2"], color="#F18F01", linewidth=0.9, label="flow2")
    ymin = float(min(result["flow1"].min(), result["flow2"].min()))
    ymax = float(max(result["flow1"].max(), result["flow2"].max()))
    axes[0].fill_between(x, ymin, ymax, where=leak_mask, color="#C73E1D", alpha=0.12, label="true leak")
    axes[0].set_ylabel("Flow")
    axes[0].legend(loc="upper right")
    axes[0].set_title("Flow Signals")

    axes[1].plot(x, result["base_signal"], color="#2E86AB", linewidth=0.8, alpha=0.75, label="base signal")
    axes[1].plot(x, result["flow_sta"], color="#F18F01", linewidth=0.9, label="STA")
    axes[1].plot(x, result["flow_lta"], color="#009988", linewidth=0.9, label="LTA")
    bmin = float(np.nanpercentile(result["base_signal"], 1))
    bmax = float(np.nanpercentile(result["base_signal"], 99))
    axes[1].fill_between(x, bmin, bmax, where=leak_mask, color="#C73E1D", alpha=0.12)
    axes[1].set_ylim(bmin, bmax)
    axes[1].set_ylabel("Base / Avg")
    axes[1].legend(loc="upper right")
    axes[1].set_title("Flow STA/LTA Components")

    axes[2].plot(
        x,
        result["score_flow_stalta_smooth"],
        color="#A23B72",
        linewidth=0.9,
        label="STA-LTA score",
    )
    axes[2].axhline(threshold, color="#C73E1D", linestyle="--", linewidth=1.1, label="threshold")
    smin = float(np.nanpercentile(result["score_flow_stalta_smooth"], 1))
    smax = float(np.nanpercentile(result["score_flow_stalta_smooth"], 99))
    if np.isclose(smin, smax):
        smin -= 1.0
        smax += 1.0
    axes[2].fill_between(x, smin, smax, where=leak_mask, color="#C73E1D", alpha=0.12, label="true leak")
    axes[2].set_ylim(smin, smax)
    axes[2].set_ylabel("Score")
    axes[2].legend(loc="upper right")
    axes[2].set_title("Flow STA/LTA Score")

    axes[3].fill_between(x, 0.58, 0.95, where=leak_mask, color="#2E86AB", alpha=0.9, step="post")
    axes[3].fill_between(x, 0.05, 0.42, where=pred_mask, color="#C73E1D", alpha=0.9, step="post")
    axes[3].set_ylim(0, 1)
    axes[3].set_yticks([0.24, 0.76])
    axes[3].set_yticklabels(["Pred", "True"])
    axes[3].set_xlabel("Sample Index")
    axes[3].set_title("Leak Interval Comparison")

    true_proxy = plt.Line2D([0], [0], color="#2E86AB", linewidth=8, label="true leak")
    pred_proxy = plt.Line2D([0], [0], color="#C73E1D", linewidth=8, label="predicted leak")
    axes[3].legend(handles=[true_proxy, pred_proxy], loc="upper right")

    for ax in axes:
        ax.grid(True, alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    png_path = os.path.join(args.output_dir, "flow_stalta_detection_visualization.png")
    svg_path = os.path.join(args.output_dir, "flow_stalta_detection_visualization.svg")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    interval_png_path, interval_svg_path = plot_interval_only(result, args)
    return png_path, svg_path, interval_png_path, interval_svg_path


def plot_interval_only(result, args):
    os.makedirs(args.output_dir, exist_ok=True)
    x = np.arange(len(result))
    leak_mask = result["label"].to_numpy(dtype=bool)
    pred_mask = result["pred_flow_stalta"].to_numpy(dtype=bool)

    fig, ax = plt.subplots(figsize=(14, 2.8))
    ax.fill_between(x, 0.58, 0.95, where=leak_mask, color="#2E86AB", alpha=0.95, step="post")
    ax.fill_between(x, 0.05, 0.42, where=pred_mask, color="#C73E1D", alpha=0.95, step="post")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.24, 0.76])
    ax.set_yticklabels(["Predicted leak", "True leak"])
    ax.set_xlabel("Sample Index")
    ax.set_title("Flow STA/LTA Leak Interval Comparison")
    ax.grid(True, axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    true_proxy = plt.Line2D([0], [0], color="#2E86AB", linewidth=8, label="true leak")
    pred_proxy = plt.Line2D([0], [0], color="#C73E1D", linewidth=8, label="predicted leak")
    ax.legend(handles=[true_proxy, pred_proxy], loc="upper right")

    fig.tight_layout()
    png_path = os.path.join(args.output_dir, "flow_stalta_interval_comparison.png")
    svg_path = os.path.join(args.output_dir, "flow_stalta_interval_comparison.svg")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, svg_path


def main():
    args = parse_args()
    df = load_data(args)
    result, threshold, base_name = build_model(df, args)
    metrics = evaluate(result)
    csv_path, metrics_path = save_outputs(result, metrics, threshold, base_name, args)
    png_path, svg_path, interval_png_path, interval_svg_path = plot_results(result, threshold, args)

    print("Threshold: {:.6f}".format(threshold))
    print("Saved flow STA/LTA result csv to: {}".format(csv_path))
    print("Saved flow STA/LTA metrics to: {}".format(metrics_path))
    print("Saved flow STA/LTA visualization to: {}".format(png_path))
    print("Saved flow STA/LTA SVG visualization to: {}".format(svg_path))
    print("Saved interval comparison to: {}".format(interval_png_path))
    print("Saved interval comparison SVG to: {}".format(interval_svg_path))


if __name__ == "__main__":
    main()
