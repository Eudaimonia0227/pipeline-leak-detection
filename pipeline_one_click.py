import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd):
    print("\n[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def latest_prediction_npz(results_root: Path) -> Path:
    candidates = []
    for path in results_root.rglob("predictions.npz"):
        if path.parent.name in {"mechanism_model", "fusion"}:
            continue
        candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f"No smart-model predictions.npz found under {results_root}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def latest_metrics_json_for(prediction_path: Path) -> Path:
    metrics_path = prediction_path.with_name("metrics.json")
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found beside prediction file: {metrics_path}")
    return metrics_path


def main():
    parser = argparse.ArgumentParser(description="One-click pipeline for smart model, mechanism model, and D-S fusion.")
    parser.add_argument("--dataset", default="small")
    parser.add_argument("--mode", default="tl", choices=["sl", "ft", "tl"])
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--smart-model", default="mfcann")
    parser.add_argument("--smart-data-path", default=None)
    parser.add_argument("--smart-seq-len", type=int, default=None)
    parser.add_argument("--smart-batch-size", type=int, default=None)
    parser.add_argument("--smart-train-ratio", type=float, default=None)
    parser.add_argument("--smart-epochs", type=int, default=None)
    parser.add_argument("--smart-lr", type=float, default=None)
    parser.add_argument("--smart-window-stride", type=int, default=None)
    parser.add_argument("--smart-load-from", default=None)
    parser.add_argument("--mechanism-input", default="./Data/smalldenoise/test.csv")
    parser.add_argument("--mechanism-output-dir", default="./results/mechanism_model")
    parser.add_argument("--flow-stalta-input", default=None, help="Input csv for optional flow STA/LTA model. Defaults to --mechanism-input when enabled.")
    parser.add_argument("--flow-stalta-output-dir", default="./results/flow_stalta_model")
    parser.add_argument("--flow-stalta-script", default="flow_stalta_model.py")
    parser.add_argument("--enable-flow-stalta", action="store_true", help="Run flow STA/LTA and include it in D-S fusion.")
    parser.add_argument("--flow-score-mode", default="signed_residual", choices=["signed_residual", "abs_residual", "loss_ratio"])
    parser.add_argument("--flow-sta-window", type=int, default=20)
    parser.add_argument("--flow-lta-window", type=int, default=200)
    parser.add_argument("--flow-smooth-window", type=int, default=25)
    parser.add_argument("--fusion-output-dir", default="./results/fusion")
    parser.add_argument("--figure-output-dir", default="./pic/figures")
    parser.add_argument("--fusion-figure-output-dir", default="./pic/fusion_figures")
    parser.add_argument("--smart-result", default=None, help="Optional smart-model predictions.npz path. If omitted, the newest one under results/ is used.")
    parser.add_argument("--skip-plot", action="store_true", help="Skip automatic figure generation.")
    parser.add_argument("--smart-script", default="starter.py")
    parser.add_argument("--plot-script", default="pic/plot_results.py")
    parser.add_argument("--mechanism-script", default="LS_main_new.py")
    parser.add_argument("--fusion-script", default="ds_fusion.py")
    parser.add_argument("--fusion-plot-script", default="plot_fusion_results.py")
    args = parser.parse_args()

    py = sys.executable

    smart_cmd = [py, args.smart_script, "--dataset", args.dataset, "--mode", args.mode, "--seed", str(args.seed), "--model", args.smart_model]
    if args.smart_data_path is not None:
        smart_cmd += ["--data-path", args.smart_data_path]
    if args.smart_seq_len is not None:
        smart_cmd += ["--seq-len", str(args.smart_seq_len)]
    if args.smart_batch_size is not None:
        smart_cmd += ["--batch-size", str(args.smart_batch_size)]
    if args.smart_train_ratio is not None:
        smart_cmd += ["--train-ratio", str(args.smart_train_ratio)]
    if args.smart_epochs is not None:
        smart_cmd += ["--epochs", str(args.smart_epochs)]
    if args.smart_lr is not None:
        smart_cmd += ["--lr", str(args.smart_lr)]
    if args.smart_window_stride is not None:
        smart_cmd += ["--window-stride", str(args.smart_window_stride)]
    if args.smart_load_from is not None:
        smart_cmd += ["--load-from", args.smart_load_from]

    run(smart_cmd)

    smart_result = Path(args.smart_result) if args.smart_result else latest_prediction_npz(Path("results"))
    smart_metrics = latest_metrics_json_for(smart_result)

    if not args.skip_plot:
        print("\n========== Plot smart model results ==========")
        plot_cmd = [
            py,
            args.plot_script,
            "--result",
            str(smart_metrics),
            "--pred",
            str(smart_result),
            "--out",
            args.figure_output_dir,
        ]
        try:
            run(plot_cmd)
        except subprocess.CalledProcessError as exc:
            print("[WARN] Plotting step failed, but the core pipeline has completed.")
            print("[WARN] You can re-run pic/plot_results.py separately for debugging.")
            print(exc)

    print("\n========== Run and plot mechanism model results ==========")
    mechanism_cmd = [py, args.mechanism_script, "--input_path", args.mechanism_input, "--output_dir", args.mechanism_output_dir]
    run(mechanism_cmd)

    flow_csv = None
    if args.enable_flow_stalta:
        print("\n========== Run flow STA/LTA model results ==========")
        flow_input = args.flow_stalta_input or args.mechanism_input
        flow_cmd = [
            py,
            args.flow_stalta_script,
            "--input_path",
            flow_input,
            "--output_dir",
            args.flow_stalta_output_dir,
            "--score_mode",
            args.flow_score_mode,
            "--sta_window",
            str(args.flow_sta_window),
            "--lta_window",
            str(args.flow_lta_window),
            "--smooth_window",
            str(args.flow_smooth_window),
            "--threshold_mode",
            "best_f1",
        ]
        run(flow_cmd)
        flow_csv = Path(args.flow_stalta_output_dir) / "flow_stalta_detection_results.csv"

    fusion_cmd = [
        py,
        args.fusion_script,
        "--mechanism_csv",
        str(Path(args.mechanism_output_dir) / "mechanism_detection_results.csv"),
        "--smart_result",
        str(smart_result),
        "--output_dir",
        args.fusion_output_dir,
    ]
    if flow_csv is not None:
        fusion_cmd += ["--flow_csv", str(flow_csv)]
    run(fusion_cmd)

    if not args.skip_plot:
        print("\n========== Plot fusion results ==========")
        fusion_plot_cmd = [
            py,
            args.fusion_plot_script,
            "--fusion-csv",
            str(Path(args.fusion_output_dir) / "ds_fusion_results.csv"),
            "--metrics",
            str(Path(args.fusion_output_dir) / "ds_fusion_metrics.json"),
            "--out",
            args.fusion_figure_output_dir,
        ]
        try:
            run(fusion_plot_cmd)
        except subprocess.CalledProcessError as exc:
            print("[WARN] Fusion plotting step failed, but fusion csv/json have been generated.")
            print(exc)

    print("\nPipeline completed.")
    print("Smart result:", smart_result)
    print("Mechanism result:", Path(args.mechanism_output_dir) / "mechanism_detection_results.csv")
    if flow_csv is not None:
        print("Flow STA/LTA result:", flow_csv)
    print("Fusion result:", Path(args.fusion_output_dir) / "ds_fusion_results.csv")
    print("Smart figures:", args.figure_output_dir)
    print("Mechanism figures:", args.mechanism_output_dir)
    print("Fusion figures:", args.fusion_figure_output_dir)


if __name__ == "__main__":
    main()
