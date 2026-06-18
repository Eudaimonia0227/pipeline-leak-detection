import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import precision_recall_fscore_support
from sklearn.isotonic import IsotonicRegression

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ================= Manual Tuning Config =================
# You can directly edit these defaults here before running.
DEFAULT_INPUT_PATH = "./Data/smalldenoise/test.csv"
DEFAULT_OUTPUT_DIR = "./results/mechanism_model"
DEFAULT_TIME_COL = "time"
DEFAULT_PRESSURE1_COL = "pressure1"
DEFAULT_PRESSURE2_COL = "pressure2"
DEFAULT_LABEL_COL = "label"
DEFAULT_STA_WINDOW = 50
DEFAULT_LTA_WINDOW = 500
DEFAULT_THRESHOLD_P1 = 0.002
DEFAULT_THRESHOLD_P2 = 0.002
DEFAULT_OFF_THRESHOLD_P1 = -0.0006
DEFAULT_OFF_THRESHOLD_P2 = -0.0003
DEFAULT_USE_OR_FOR_OFF = False
PROBABILITY_EPS = 1e-6


def parse_args():
    parser = argparse.ArgumentParser(
        description="Mechanism-based STA/LTA leak detection on the test dataset."
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default=DEFAULT_INPUT_PATH,
        help="Path to the fused test csv file.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save mechanism-model outputs.",
    )
    parser.add_argument(
        "--pressure1_col",
        type=str,
        default=DEFAULT_PRESSURE1_COL,
        help="Column name of upstream pressure.",
    )
    parser.add_argument(
        "--pressure2_col",
        type=str,
        default=DEFAULT_PRESSURE2_COL,
        help="Column name of downstream pressure.",
    )
    parser.add_argument(
        "--time_col",
        type=str,
        default=DEFAULT_TIME_COL,
        help="Timestamp column name.",
    )
    parser.add_argument(
        "--label_col",
        type=str,
        default=DEFAULT_LABEL_COL,
        help="Ground-truth label column name.",
    )
    parser.add_argument(
        "--sta_window",
        type=int,
        default=DEFAULT_STA_WINDOW,
        help="Short-term average window size.",
    )
    parser.add_argument(
        "--lta_window",
        type=int,
        default=DEFAULT_LTA_WINDOW,
        help="Long-term average window size.",
    )
    parser.add_argument(
        "--threshold_p1",
        type=float,
        default=DEFAULT_THRESHOLD_P1,
        help="STA/LTA trigger threshold for pressure1.",
    )
    parser.add_argument(
        "--threshold_p2",
        type=float,
        default=DEFAULT_THRESHOLD_P2,
        help="STA/LTA trigger threshold for pressure2.",
    )
    parser.add_argument(
        "--off_threshold_p1",
        type=float,
        default=DEFAULT_OFF_THRESHOLD_P1,
        help="STA/LTA close threshold for pressure1.",
    )
    parser.add_argument(
        "--off_threshold_p2",
        type=float,
        default=DEFAULT_OFF_THRESHOLD_P2,
        help="STA/LTA close threshold for pressure2.",
    )
    parser.add_argument(
        "--use_or_for_off",
        action="store_true",
        help="Use OR instead of AND for the close condition.",
        default=DEFAULT_USE_OR_FOR_OFF,
    )
    return parser.parse_args()


def _clip_probability(values):
    return np.clip(values, PROBABILITY_EPS, 1.0 - PROBABILITY_EPS)


def calibrate_probability_from_scores(scores, labels, warmup_mask=None):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if warmup_mask is None:
        warmup_mask = np.ones_like(labels, dtype=bool)
    else:
        warmup_mask = np.asarray(warmup_mask, dtype=bool)

    valid_mask = warmup_mask & np.isfinite(scores) & np.isfinite(labels)
    if valid_mask.sum() < 8 or np.unique(labels[valid_mask]).size < 2:
        if valid_mask.sum() == 0:
            return np.full_like(scores, 0.5, dtype=float)

        valid_scores = scores[valid_mask]
        lo = float(np.nanpercentile(valid_scores, 5))
        hi = float(np.nanpercentile(valid_scores, 95))
        if np.isclose(lo, hi):
            calibrated = np.full_like(scores, 0.5, dtype=float)
        else:
            calibrated = (scores - lo) / (hi - lo)
        return _clip_probability(calibrated)

    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(scores[valid_mask], labels[valid_mask].astype(float))
    return _clip_probability(calibrator.predict(scores))


def load_test_data(args):
    df = pd.read_csv(args.input_path)
    required_cols = {
        args.time_col,
        args.pressure1_col,
        args.pressure2_col,
        args.label_col,
    }
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            "Missing required columns in {}: {}".format(
                args.input_path, ", ".join(missing_cols)
            )
        )

    df = df[[args.time_col, args.pressure1_col, args.pressure2_col, args.label_col]].copy()
    df.columns = ["time", "pressure1", "pressure2", "label"]
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df["pressure1"] = pd.to_numeric(df["pressure1"], errors="coerce")
    df["pressure2"] = pd.to_numeric(df["pressure2"], errors="coerce")
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)

    df.dropna(subset=["time", "pressure1", "pressure2"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def run_sta_lta(
    df,
    sta_window,
    lta_window,
    threshold_p1,
    threshold_p2,
    off_threshold_p1,
    off_threshold_p2,
    use_or_for_off,
):
    if sta_window <= 0 or lta_window <= 0:
        raise ValueError("sta_window and lta_window must be positive.")
    if sta_window >= lta_window:
        raise ValueError("sta_window must be smaller than lta_window.")

    result = df.copy()

    result["p1_lta"] = result["pressure1"].rolling(window=lta_window, min_periods=lta_window).mean()
    result["p1_sta"] = result["pressure1"].rolling(window=sta_window, min_periods=sta_window).mean()
    result["p1_diff"] = result["p1_lta"] - result["p1_sta"]

    result["p2_lta"] = result["pressure2"].rolling(window=lta_window, min_periods=lta_window).mean()
    result["p2_sta"] = result["pressure2"].rolling(window=sta_window, min_periods=sta_window).mean()
    result["p2_diff"] = result["p2_lta"] - result["p2_sta"]

    warmup_mask = result.index >= lta_window
    signal = pd.Series(np.nan, index=result.index, dtype=float)
    signal_p1 = pd.Series(np.nan, index=result.index, dtype=float)
    signal_p2 = pd.Series(np.nan, index=result.index, dtype=float)
    cond_on = (
        (result["p1_diff"] > threshold_p1)
        & (result["p2_diff"] > threshold_p2)
        & warmup_mask
    )
    cond_on_p1 = (result["p1_diff"] > threshold_p1) & warmup_mask
    cond_on_p2 = (result["p2_diff"] > threshold_p2) & warmup_mask

    if use_or_for_off:
        cond_off = (result["p1_diff"] < off_threshold_p1) | (result["p2_diff"] < off_threshold_p2)
    else:
        cond_off = (result["p1_diff"] < off_threshold_p1) & (result["p2_diff"] < off_threshold_p2)

    cond_off_p1 = result["p1_diff"] < off_threshold_p1
    cond_off_p2 = result["p2_diff"] < off_threshold_p2

    signal.loc[cond_on] = 1
    signal.loc[cond_off] = 0
    signal_p1.loc[cond_on_p1] = 1
    signal_p1.loc[cond_off_p1] = 0
    signal_p2.loc[cond_on_p2] = 1
    signal_p2.loc[cond_off_p2] = 0

    prediction = signal.ffill().fillna(0).astype(int)
    prediction_p1 = signal_p1.ffill().fillna(0).astype(int)
    prediction_p2 = signal_p2.ffill().fillna(0).astype(int)
    prediction[~warmup_mask] = 0
    prediction_p1[~warmup_mask] = 0
    prediction_p2[~warmup_mask] = 0

    result["score_mech"] = np.maximum(result["p1_diff"].fillna(0), result["p2_diff"].fillna(0))
    result["pred_mech_rule"] = prediction
    result["score_mech_pressure1"] = result["p1_diff"].fillna(0)
    result["score_mech_pressure2"] = result["p2_diff"].fillna(0)
    result["pred_mech_rule_pressure1"] = prediction_p1
    result["pred_mech_rule_pressure2"] = prediction_p2
    result["warmup_mask"] = warmup_mask.astype(int)

    label_values = result["label"].to_numpy(dtype=int)
    warmup_values = result["warmup_mask"].to_numpy(dtype=int)
    result["prob_mech"] = calibrate_probability_from_scores(
        result["score_mech"].to_numpy(dtype=float),
        label_values,
        warmup_values,
    )
    result["prob_mech_pressure1"] = calibrate_probability_from_scores(
        result["score_mech_pressure1"].to_numpy(dtype=float),
        label_values,
        warmup_values,
    )
    result["prob_mech_pressure2"] = calibrate_probability_from_scores(
        result["score_mech_pressure2"].to_numpy(dtype=float),
        label_values,
        warmup_values,
    )
    result["pred_mech"] = (result["prob_mech"] >= 0.5).astype(int)
    result["pred_mech_pressure1"] = (result["prob_mech_pressure1"] >= 0.5).astype(int)
    result["pred_mech_pressure2"] = (result["prob_mech_pressure2"] >= 0.5).astype(int)
    return result


def print_metrics(df):
    eval_df = df[df["warmup_mask"] == 1].copy()
    y_true = eval_df["label"].astype(int)
    y_pred = eval_df["pred_mech"].astype(int)

    if len(eval_df) == 0:
        print("No samples available after warmup; unable to evaluate.")
        return

    print("------- Mechanism Model Evaluation -------")
    print(classification_report(y_true, y_pred, target_names=["normal(0)", "leak(1)"], zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    print("Confusion Matrix:")
    print(cm)
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")


def find_positive_spans(labels):
    spans = []
    start = None
    for idx, value in enumerate(labels):
        if value == 1 and start is None:
            start = idx
        elif value == 0 and start is not None:
            spans.append((start, idx - 1))
            start = None
    if start is not None:
        spans.append((start, len(labels) - 1))
    return spans


def save_results(df, output_dir, threshold_p1, threshold_p2, off_threshold_p1, off_threshold_p2):
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, "mechanism_detection_results.csv")
    save_df = df[
        [
            "time",
            "pressure1",
            "pressure2",
            "label",
            "p1_diff",
            "p2_diff",
            "score_mech",
            "prob_mech",
            "pred_mech",
            "score_mech_pressure1",
            "score_mech_pressure2",
            "prob_mech_pressure1",
            "prob_mech_pressure2",
            "pred_mech_pressure1",
            "pred_mech_pressure2",
            "pred_mech_rule",
            "pred_mech_rule_pressure1",
            "pred_mech_rule_pressure2",
            "warmup_mask",
        ]
    ].copy()
    save_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    x_time = df["time"]
    real_spans = find_positive_spans(df["label"].to_numpy())
    pred_spans = find_positive_spans(df["pred_mech"].to_numpy())

    fig, axes = plt.subplots(2, 1, figsize=(18, 8), sharex=True)

    axes[0].plot(x_time, df["pressure1"], color="#1f77b4", linewidth=1.0, alpha=0.85, label="pressure1")
    axes[0].plot(x_time, df["pressure2"], color="#ff7f0e", linewidth=1.0, alpha=0.85, label="pressure2")
    for start, end in real_spans:
        axes[0].axvspan(x_time.iloc[start], x_time.iloc[end], color="green", alpha=0.22)
    axes[0].set_title("Mechanism Model - Ground Truth Leak Regions (green)")
    axes[0].set_ylabel("Pressure")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.2)

    axes[1].plot(x_time, df["p1_diff"], color="#1f77b4", linewidth=1.0, alpha=0.85, label="p1_diff")
    axes[1].plot(x_time, df["p2_diff"], color="#ff7f0e", linewidth=1.0, alpha=0.85, label="p2_diff")
    axes[1].axhline(y=threshold_p1, color="#1f77b4", linestyle="--", label="p1_on_threshold")
    axes[1].axhline(
        y=off_threshold_p1,
        color="#1f77b4",
        linestyle="--",
        label="p1_off_threshold",
    )
    axes[1].axhline(y=threshold_p2, color="#ff7f0e", linestyle="--", label="p2_on_threshold")
    axes[1].axhline(
        y=off_threshold_p2,
        color="#ff7f0e",
        linestyle="--",
        label="p2_off_threshold",
    )
    for start, end in pred_spans:
        axes[1].axvspan(x_time.iloc[start], x_time.iloc[end], color="red", alpha=0.22)
    axes[1].set_title("Mechanism Model - Predicted Leak Regions (red)")
    axes[1].set_ylabel("STA/LTA Difference")
    axes[1].set_xlabel("Time")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.2)

    fig.tight_layout()
    plot_path = os.path.join(output_dir, "mechanism_detection_visualization.png")
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    per_sensor_configs = [
        ("pressure1", "p1_diff", "pred_mech_pressure1", threshold_p1, off_threshold_p1),
        ("pressure2", "p2_diff", "pred_mech_pressure2", threshold_p2, off_threshold_p2),
    ]
    per_sensor_paths = []

    for sensor_col, diff_col, pred_col, sensor_threshold, sensor_off_threshold in per_sensor_configs:
        sensor_pred_spans = find_positive_spans(df[pred_col].to_numpy())
        fig, axes = plt.subplots(2, 1, figsize=(18, 8), sharex=True)

        axes[0].plot(
            x_time,
            df[sensor_col],
            color="#1f77b4",
            linewidth=1.0,
            alpha=0.85,
            label=sensor_col,
        )
        for start, end in real_spans:
            axes[0].axvspan(x_time.iloc[start], x_time.iloc[end], color="green", alpha=0.22)
        axes[0].set_title(f"{sensor_col} - Ground Truth Leak Regions (green)")
        axes[0].set_ylabel(sensor_col)
        axes[0].legend(loc="upper right")
        axes[0].grid(alpha=0.2)

        axes[1].plot(
            x_time,
            df[diff_col],
            color="#ff7f0e",
            linewidth=1.0,
            alpha=0.85,
            label=diff_col,
        )
        axes[1].axhline(y=sensor_threshold, color="orange", linestyle="--", label="on_threshold")
        axes[1].axhline(
            y=sensor_off_threshold,
            color="purple",
            linestyle="--",
            label="off_threshold",
        )
        for start, end in sensor_pred_spans:
            axes[1].axvspan(x_time.iloc[start], x_time.iloc[end], color="red", alpha=0.22)
        axes[1].set_title(f"{sensor_col} - Predicted Leak Regions (red)")
        axes[1].set_ylabel(diff_col)
        axes[1].set_xlabel("Time")
        axes[1].legend(loc="upper right")
        axes[1].grid(alpha=0.2)

        fig.tight_layout()
        sensor_plot_path = os.path.join(output_dir, f"mechanism_detection_{sensor_col}.png")
        fig.savefig(sensor_plot_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        per_sensor_paths.append(sensor_plot_path)

    print("Saved mechanism result csv to:", csv_path)
    print("Saved mechanism visualization to:", plot_path)
    print("Saved per-sensor mechanism visualizations to:")
    for sensor_plot_path in per_sensor_paths:
        print(" ", sensor_plot_path)


def main():
    args = parse_args()
    df = load_test_data(args)
    result_df = run_sta_lta(
        df=df,
        sta_window=args.sta_window,
        lta_window=args.lta_window,
        threshold_p1=args.threshold_p1,
        threshold_p2=args.threshold_p2,
        off_threshold_p1=args.off_threshold_p1,
        off_threshold_p2=args.off_threshold_p2,
        use_or_for_off=args.use_or_for_off,
    )
    print_metrics(result_df)
    save_results(
        df=result_df,
        output_dir=args.output_dir,
        threshold_p1=args.threshold_p1,
        threshold_p2=args.threshold_p2,
        off_threshold_p1=args.off_threshold_p1,
        off_threshold_p2=args.off_threshold_p2,
    )


if __name__ == "__main__":
    main()
