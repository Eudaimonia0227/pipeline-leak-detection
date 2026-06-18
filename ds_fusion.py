import argparse
import json
import os

import numpy as np
import pandas as pd


EPS = 1e-9


def clip_prob(x):
    return np.clip(np.asarray(x, dtype=float), EPS, 1.0 - EPS)


def ds_combine_binary(p1, p2, alpha=1.0):
    p1 = clip_prob(p1)
    p2 = clip_prob(p2)
    if alpha != 1.0:
        p1 = np.power(p1, alpha)
        p2 = np.power(p2, alpha)
        p1 = p1 / (p1 + (1.0 - p1))
        p2 = p2 / (p2 + (1.0 - p2))

    m1_leak = p1
    m1_normal = 1.0 - p1
    m2_leak = p2
    m2_normal = 1.0 - p2

    conflict = m1_leak * m2_normal + m1_normal * m2_leak
    denom = np.maximum(1.0 - conflict, EPS)

    fused_leak = (m1_leak * m2_leak) / denom
    fused_normal = (m1_normal * m2_normal) / denom
    fused_uncertainty = conflict / denom
    fused_leak = clip_prob(fused_leak)
    fused_normal = clip_prob(fused_normal)
    fused_uncertainty = np.clip(fused_uncertainty, 0.0, 1.0)
    return fused_leak, fused_normal, fused_uncertainty, conflict


def ds_combine_many_binary(probabilities):
    if len(probabilities) < 2:
        raise ValueError("At least two probability arrays are required for D-S fusion.")

    fused = clip_prob(probabilities[0])
    conflict_history = []
    uncertainty_history = []
    normal = 1.0 - fused
    for prob in probabilities[1:]:
        fused, normal, uncertainty, conflict = ds_combine_binary(fused, prob)
        conflict_history.append(conflict)
        uncertainty_history.append(uncertainty)

    mean_conflict = np.mean(np.vstack(conflict_history), axis=0)
    mean_uncertainty = np.mean(np.vstack(uncertainty_history), axis=0)
    return fused, normal, mean_uncertainty, mean_conflict


def load_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext == ".npz":
        data = np.load(path, allow_pickle=True)
        return {k: data[k] for k in data.files}
    raise ValueError(f"Unsupported input format: {path}")


def load_smart_payload(path):
    data = np.load(path, allow_pickle=True)
    payload = {k: data[k] for k in data.files}
    probs = payload.get("probs")
    prob_leak = payload.get("prob_leak")
    y_true = np.asarray(payload.get("y_true", payload.get("trgs", [])), dtype=int)
    expected_len = len(y_true)
    if prob_leak is not None and np.asarray(prob_leak).size > 0:
        smart_prob = np.asarray(prob_leak, dtype=float).reshape(-1)
        if expected_len > 0 and smart_prob.size == expected_len * 2:
            smart_prob = smart_prob.reshape(expected_len, 2)[:, 1]
    elif probs is None or np.asarray(probs).size == 0:
        raise ValueError(f"No probability array found in {path}")
    else:
        probs = np.asarray(probs, dtype=float)
        if probs.ndim == 1:
            if expected_len > 0 and probs.size == expected_len * 2:
                smart_prob = probs.reshape(expected_len, 2)[:, 1]
            elif probs.size % 2 == 0:
                smart_prob = probs.reshape(-1, 2)[:, 1]
            else:
                smart_prob = probs.reshape(-1)
        else:
            smart_prob = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
    metadata = {
        "end_idx": np.asarray(payload.get("window_end_idx", []), dtype=int),
        "start_idx": np.asarray(payload.get("window_start_idx", []), dtype=int),
        "y_true": y_true,
    }
    return smart_prob, metadata, payload


def extract_arrays(mech_path, smart_path, mech_col, label_col, flow_path=None, flow_col=None):
    mech = pd.read_csv(mech_path)
    smart_prob, metadata, smart_payload = load_smart_payload(smart_path)
    flow = pd.read_csv(flow_path) if flow_path else None

    mech_prob = np.asarray(mech[mech_col], dtype=float)
    label = np.asarray(mech[label_col], dtype=int)
    flow_prob = None
    if flow is not None:
        if flow_col not in flow.columns:
            raise ValueError(f"Flow probability column not found: {flow_col}")
        if len(flow) != len(mech):
            raise ValueError(
                f"Flow CSV length ({len(flow)}) must match mechanism CSV length ({len(mech)}) before smart-window alignment."
            )
        flow_prob = np.asarray(flow[flow_col], dtype=float)

    end_idx = metadata.get("end_idx", np.array([], dtype=int))
    if end_idx.size == 0:
        arrays = [mech_prob, smart_prob, label]
        if flow_prob is not None:
            arrays.append(flow_prob)
        n = min(len(arr) for arr in arrays)
        aligned_df = mech.iloc[:n].copy()
        if flow_prob is None:
            return mech_prob[:n], smart_prob[:n], None, label[:n], aligned_df, metadata
        return mech_prob[:n], smart_prob[:n], flow_prob[:n], label[:n], aligned_df, metadata

    valid = (end_idx >= 0) & (end_idx < len(mech_prob))
    end_idx = end_idx[valid]
    smart_prob = smart_prob[: len(end_idx)]
    label = metadata.get("y_true", label)[: len(end_idx)]
    mech_prob = mech_prob[end_idx]
    if flow_prob is not None:
        flow_prob = flow_prob[end_idx]
    aligned_df = mech.iloc[end_idx].copy().reset_index(drop=True)
    return mech_prob, smart_prob, flow_prob, label, aligned_df, metadata


def main():
    parser = argparse.ArgumentParser(description="Fuse mechanism and intelligent model probabilities with D-S.")
    parser.add_argument("--mechanism_csv", default="./results/mechanism_model/mechanism_detection_results.csv")
    parser.add_argument("--smart_result", default="./results/small_20260507_151633/predictions.npz")
    parser.add_argument("--flow_csv", default=None, help="Optional flow STA/LTA result csv for three-source fusion.")
    parser.add_argument("--mechanism_prob_col", default="prob_mech")
    parser.add_argument("--flow_prob_col", default="prob_flow_stalta")
    parser.add_argument("--smart_prob_col", default="probs")
    parser.add_argument("--label_col", default="label")
    parser.add_argument("--output_dir", default="./results/fusion")
    parser.add_argument("--alpha_mech", type=float, default=1.0)
    parser.add_argument("--alpha_smart", type=float, default=1.0)
    parser.add_argument("--alpha_flow", type=float, default=1.0)
    args = parser.parse_args()

    mech_prob, smart_prob, flow_prob, label, df, metadata = extract_arrays(
        args.mechanism_csv,
        args.smart_result,
        args.mechanism_prob_col,
        args.label_col,
        flow_path=args.flow_csv,
        flow_col=args.flow_prob_col,
    )

    mech_prob = clip_prob(mech_prob)
    smart_prob = clip_prob(smart_prob)
    if flow_prob is not None:
        flow_prob = clip_prob(flow_prob)

    if args.alpha_mech != 1.0:
        mech_prob = np.power(mech_prob, args.alpha_mech)
        mech_prob = mech_prob / (mech_prob + np.power(1.0 - mech_prob, args.alpha_mech))
    if args.alpha_smart != 1.0:
        smart_prob = np.power(smart_prob, args.alpha_smart)
        smart_prob = smart_prob / (smart_prob + np.power(1.0 - smart_prob, args.alpha_smart))
    if flow_prob is not None and args.alpha_flow != 1.0:
        flow_prob = np.power(flow_prob, args.alpha_flow)
        flow_prob = flow_prob / (flow_prob + np.power(1.0 - flow_prob, args.alpha_flow))

    if flow_prob is None:
        fused_prob, fused_normal, fused_uncertainty, conflict = ds_combine_binary(mech_prob, smart_prob)
        fusion_sources = ["mechanism", "smart"]
    else:
        fused_prob, fused_normal, fused_uncertainty, conflict = ds_combine_many_binary(
            [mech_prob, flow_prob, smart_prob]
        )
        fusion_sources = ["mechanism", "flow", "smart"]
    fused_pred = (fused_prob >= 0.5).astype(int)

    os.makedirs(args.output_dir, exist_ok=True)
    out_csv = os.path.join(args.output_dir, "ds_fusion_results.csv")
    out_json = os.path.join(args.output_dir, "ds_fusion_metrics.json")

    result_df = df.copy()
    result_df["prob_mech"] = mech_prob
    if flow_prob is not None:
        result_df["prob_flow"] = flow_prob
    result_df["prob_smart"] = smart_prob
    result_df["prob_fused"] = fused_prob
    result_df["prob_fused_normal"] = fused_normal
    result_df["prob_fused_uncertainty"] = fused_uncertainty
    result_df["conflict"] = conflict
    result_df["pred_fused"] = fused_pred
    result_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    y_true = label
    acc = float((fused_pred == y_true).mean())
    tp = int(((fused_pred == 1) & (y_true == 1)).sum())
    tn = int(((fused_pred == 0) & (y_true == 0)).sum())
    fp = int(((fused_pred == 1) & (y_true == 0)).sum())
    fn = int(((fused_pred == 0) & (y_true == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, EPS)

    metrics = {
        "accuracy": acc,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "mean_conflict": float(np.mean(conflict)),
        "mean_fused_prob": float(np.mean(fused_prob)),
        "fusion_sources": fusion_sources,
    }
    if flow_prob is not None:
        metrics["mean_prob_flow"] = float(np.mean(flow_prob))
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("Saved:", out_csv)
    print("Saved:", out_json)
    print(metrics)


if __name__ == "__main__":
    main()
