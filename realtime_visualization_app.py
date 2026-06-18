import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "denoise" / "降噪后文件" / "emd" / "synthetic_sensor_data_emd_added_noise.csv"
DENOISED_PATH = ROOT / "denoise" / "降噪后文件" / "emd" / "synthetic_sensor_data_emd_added_noise_denoised.csv"
FUSION_PATH = ROOT / "results" / "fusion_three_source_optimized_smart" / "ds_fusion_results.csv"
METRICS_PATH = ROOT / "results" / "fusion_three_source_optimized_smart" / "ds_fusion_metrics.json"
EVENT_DIR = ROOT / "results" / "realtime_events"
EVENT_INDEX = EVENT_DIR / "events.json"


st.set_page_config(
    page_title="Real-Time Leak Detection",
    page_icon="",
    layout="wide",
)


def css():
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
        div[data-testid="stMetric"] {
            background: #f7f8fa;
            border: 1px solid #e5e7eb;
            padding: 12px 14px;
            border-radius: 8px;
        }
        .status-ok {
            color: #0f766e;
            font-weight: 700;
        }
        .status-alert {
            color: #b91c1c;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_csv(path):
    df = pd.read_csv(path)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
    return df


@st.cache_data(show_spinner=False)
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_event_dir():
    EVENT_DIR.mkdir(parents=True, exist_ok=True)
    if not EVENT_INDEX.exists():
        EVENT_INDEX.write_text("[]", encoding="utf-8")


def read_events():
    ensure_event_dir()
    try:
        return json.loads(EVENT_INDEX.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def write_events(events):
    ensure_event_dir()
    EVENT_INDEX.write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")


def init_state(total_len):
    defaults = {
        "cursor": 0,
        "running": False,
        "active_event": None,
        "last_saved_end": -1,
        "run_id": datetime.now().strftime("run_%Y%m%d_%H%M%S"),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    st.session_state.cursor = int(np.clip(st.session_state.cursor, 0, max(total_len - 1, 0)))


def reset_stream():
    st.session_state.cursor = 0
    st.session_state.running = False
    st.session_state.active_event = None
    st.session_state.last_saved_end = -1
    st.session_state.run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")


def x_axis(df):
    if "time" in df.columns and df["time"].notna().any():
        return df["time"]
    return np.arange(len(df))


def align_sensor_window_by_time(sensor_df, fusion_window):
    if (
        "time" not in sensor_df.columns
        or "time" not in fusion_window.columns
        or not sensor_df["time"].notna().any()
        or not fusion_window["time"].notna().any()
    ):
        return sensor_df.iloc[:0].copy()

    start_time = fusion_window["time"].iloc[0]
    end_time = fusion_window["time"].iloc[-1]
    mask = (sensor_df["time"] >= start_time) & (sensor_df["time"] <= end_time)
    aligned = sensor_df.loc[mask].copy()
    if aligned.empty:
        start_idx = int(fusion_window.index[0]) * 60
        end_idx = min(len(sensor_df), (int(fusion_window.index[-1]) + 1) * 60)
        aligned = sensor_df.iloc[start_idx:end_idx].copy()
    return aligned


def style_ax(ax):
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def denoise_realtime(raw_window, den_window, sensor):
    x = x_axis(raw_window)
    fig, ax = plt.subplots(figsize=(15, 4))
    ax.plot(x, raw_window[sensor], color="#F18F01", linewidth=1.0, alpha=0.75, label="incoming noisy")
    ax.plot(x, den_window[sensor], color="#009988", linewidth=1.25, label="real-time denoised")
    ax.set_title(f"Real-Time Denoising - {sensor}")
    ax.set_ylabel(sensor)
    ax.set_xlabel("Time" if "time" in raw_window.columns else "Sample Index")
    ax.legend(loc="upper right")
    style_ax(ax)
    fig.tight_layout()
    return fig


def denoise_event_context_plot(raw_df, den_df, event, sensor, context_minutes=10):
    if "time" not in raw_df.columns or "time" not in den_df.columns:
        return denoise_realtime(raw_df, den_df, sensor)

    start_time = pd.to_datetime(event.get("start_time"), errors="coerce")
    end_time = pd.to_datetime(event.get("end_time"), errors="coerce")
    if pd.isna(start_time) or pd.isna(end_time):
        return denoise_realtime(raw_df, den_df, sensor)

    context = pd.Timedelta(minutes=int(context_minutes))
    left = start_time - context
    right = end_time + context

    raw_window = raw_df[(raw_df["time"] >= left) & (raw_df["time"] <= right)].copy()
    den_window = den_df[(den_df["time"] >= left) & (den_df["time"] <= right)].copy()
    if raw_window.empty or den_window.empty:
        return denoise_realtime(raw_df, den_df, sensor)

    x_raw = x_axis(raw_window)
    x_den = x_axis(den_window)
    fig, ax = plt.subplots(figsize=(15, 4.8))
    ax.plot(x_raw, raw_window[sensor], color="#F18F01", linewidth=1.0, alpha=0.75, label="incoming noisy")
    ax.plot(x_den, den_window[sensor], color="#009988", linewidth=1.25, label="denoised")
    ax.axvspan(start_time, end_time, color="#C73E1D", alpha=0.18, label="leak interval")
    ax.set_title(f"Leak Event Context - {sensor}")
    ax.set_ylabel(sensor)
    ax.set_xlabel("Time")
    ax.legend(loc="upper right")
    style_ax(ax)
    fig.tight_layout()
    return fig


def probability_realtime(fusion_window):
    x = x_axis(fusion_window)
    fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=True)

    axes[0].plot(x, fusion_window["prob_smart"], color="#F18F01", linewidth=1.1, label="smart")
    axes[0].plot(x, fusion_window["prob_mech"], color="#2E86AB", linewidth=1.1, label="pressure mechanism")
    if "prob_flow" in fusion_window.columns:
        axes[0].plot(x, fusion_window["prob_flow"], color="#009988", linewidth=1.1, label="flow STA/LTA")
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=0.9)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title("Model Probabilities")
    axes[0].set_ylabel("Probability")
    axes[0].legend(loc="upper right")

    axes[1].plot(x, fusion_window["prob_fused"], color="#C73E1D", linewidth=1.4, label="fused probability")
    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=0.9, label="threshold")
    axes[1].fill_between(
        x,
        0,
        1,
        where=fusion_window["pred_fused"].astype(bool).to_numpy(),
        color="#C73E1D",
        alpha=0.14,
        label="leak alarm",
    )
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Real-Time Fusion Decision")
    axes[1].set_ylabel("Probability")
    axes[1].set_xlabel("Time" if "time" in fusion_window.columns else "Window Index")
    axes[1].legend(loc="upper right")

    for ax in axes:
        style_ax(ax)
    fig.tight_layout()
    return fig


def interval_plot(fusion_window):
    x = np.arange(len(fusion_window))
    label = fusion_window["label"].astype(int).to_numpy()
    pred = fusion_window["pred_fused"].astype(int).to_numpy()
    fig, ax = plt.subplots(figsize=(15, 2.8))
    ax.fill_between(x, 0.58, 0.95, where=label.astype(bool), color="#2E86AB", alpha=0.95, step="post", label="true leak")
    ax.fill_between(x, 0.05, 0.42, where=pred.astype(bool), color="#C73E1D", alpha=0.95, step="post", label="fusion alarm")
    ax.set_ylim(0, 1)
    ax.set_yticks([0.24, 0.76])
    ax.set_yticklabels(["Fusion", "True"])
    ax.set_xlabel("Window Index in Current View")
    ax.set_title("Real-Time Leak Interval")
    ax.legend(loc="upper right")
    ax.grid(True, axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def save_event(event, fusion_df, raw_df, den_df, status="closed"):
    ensure_event_dir()
    events = read_events()

    start = int(event["start_idx"])
    end = int(event["end_idx"])
    event_id = event.get("event_id") or f"event_{len(events) + 1:04d}_{start}_{end}"
    event_dir = EVENT_DIR / event_id
    event_dir.mkdir(parents=True, exist_ok=True)

    fusion_slice = fusion_df.iloc[start : end + 1].copy()
    # Fusion results are window-level. Raw data are sample-level; use the same index range as a readable approximation.
    raw_slice = align_sensor_window_by_time(raw_df, fusion_slice)
    den_slice = align_sensor_window_by_time(den_df, fusion_slice)

    fusion_csv = event_dir / "fusion_window.csv"
    raw_csv = event_dir / "raw_window.csv"
    den_csv = event_dir / "denoised_window.csv"
    fusion_slice.to_csv(fusion_csv, index=False, encoding="utf-8-sig")
    raw_slice.to_csv(raw_csv, index=False, encoding="utf-8-sig")
    den_slice.to_csv(den_csv, index=False, encoding="utf-8-sig")

    payload = {
        "event_id": event_id,
        "start_idx": start,
        "end_idx": end,
        "start_time": str(event["start_time"]),
        "end_time": str(event["end_time"]),
        "duration_windows": int(end - start + 1),
        "max_fused_probability": float(event["max_prob"]),
        "mean_fused_probability": float(fusion_slice["prob_fused"].mean()),
        "true_leak_ratio": float(fusion_slice["label"].mean()) if "label" in fusion_slice.columns else None,
        "status": status,
        "run_id": event.get("run_id", st.session_state.get("run_id", "manual")),
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "files": {
            "fusion_window": str(fusion_csv),
            "raw_window": str(raw_csv),
            "denoised_window": str(den_csv),
        },
    }
    (event_dir / "event.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    replaced = False
    for idx, item in enumerate(events):
        if item.get("event_id") == event_id:
            events[idx] = payload
            replaced = True
            break
    if not replaced:
        events.append(payload)
    write_events(events)
    return payload


def next_event_id(start_idx):
    events = read_events()
    max_no = 0
    for item in events:
        event_id = str(item.get("event_id", ""))
        if event_id.startswith("event_"):
            parts = event_id.split("_")
            if len(parts) >= 2 and parts[1].isdigit():
                max_no = max(max_no, int(parts[1]))
    return f"event_{max_no + 1:04d}_{int(start_idx)}"


def update_events(fusion_df, raw_df, den_df, start_idx, end_idx):
    active = st.session_state.active_event
    chunk = fusion_df.iloc[start_idx:end_idx]
    if chunk.empty:
        return

    for idx, row in chunk.iterrows():
        pred = int(row.get("pred_fused", 0))
        prob = float(row.get("prob_fused", 0.0))
        t = row.get("time", idx)
        if pred == 1 and active is None:
            active = {
                "event_id": next_event_id(idx),
                "run_id": st.session_state.get("run_id", "manual"),
                "start_idx": int(idx),
                "end_idx": int(idx),
                "start_time": t,
                "end_time": t,
                "max_prob": prob,
            }
            save_event(active, fusion_df, raw_df, den_df, status="ongoing")
        elif pred == 1 and active is not None:
            active["end_idx"] = int(idx)
            active["end_time"] = t
            active["max_prob"] = max(float(active["max_prob"]), prob)
            if int(idx) > int(active.get("last_saved_idx", -1)):
                save_event(active, fusion_df, raw_df, den_df, status="ongoing")
                active["last_saved_idx"] = int(idx)
        elif pred == 0 and active is not None:
            saved = save_event(active, fusion_df, raw_df, den_df, status="closed")
            st.session_state.last_saved_end = int(saved["end_idx"])
            active = None
    st.session_state.active_event = active


def top_status(current):
    prob = float(current.get("prob_fused", 0.0))
    pred = int(current.get("pred_fused", 0))
    label = int(current.get("label", 0))
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("当前融合概率", f"{prob:.4f}")
    c2.metric("智能模型概率", f"{float(current.get('prob_smart', 0.0)):.4f}")
    c3.metric("压力机理概率", f"{float(current.get('prob_mech', 0.0)):.4f}")
    c4.metric("流量模型概率", f"{float(current.get('prob_flow', 0.0)):.4f}" if "prob_flow" in current else "N/A")
    c5.metric("真实标签", str(label))
    if pred:
        st.markdown('<div class="status-alert">当前状态：泄漏报警</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-ok">当前状态：正常</div>', unsafe_allow_html=True)


def realtime_page(raw_df, den_df, fusion_df):
    st.subheader("实时流检测")
    total = len(fusion_df)
    init_state(total)

    with st.sidebar:
        st.header("实时参数")
        step_size = st.slider("每次推进窗口数", 1, 30, 5)
        view_size = st.slider("显示最近窗口数", 50, 500, 200, step=50)
        refresh_sec = st.slider("自动刷新间隔(s)", 0.2, 3.0, 0.8, step=0.1)
        sensor = st.selectbox("降噪展示传感器", ["pressure1", "pressure2", "flow1", "flow2"], index=0)

        c1, c2, c3 = st.columns(3)
        if c1.button("开始", use_container_width=True):
            st.session_state.running = True
        if c2.button("暂停", use_container_width=True):
            st.session_state.running = False
        if c3.button("重置", use_container_width=True):
            reset_stream()

        st.session_state.cursor = st.slider(
            "当前窗口位置",
            0,
            max(total - 1, 0),
            int(st.session_state.cursor),
            step=1,
        )

    previous_cursor = int(st.session_state.cursor)
    if st.session_state.running:
        st.session_state.cursor = min(total - 1, st.session_state.cursor + step_size)
    cursor = int(st.session_state.cursor)
    update_events(fusion_df, raw_df, den_df, previous_cursor, cursor + 1)

    current = fusion_df.iloc[cursor]
    st.caption(f"当前窗口：{cursor + 1}/{total}，时间：{current.get('time', cursor)}")
    st.caption(f"本次检测编号：{st.session_state.get('run_id', '')}")
    top_status(current)

    start = max(0, cursor - view_size + 1)
    fusion_window = fusion_df.iloc[start : cursor + 1].copy()

    raw_window = align_sensor_window_by_time(raw_df, fusion_window)
    den_window = align_sensor_window_by_time(den_df, fusion_window)

    st.pyplot(denoise_realtime(raw_window, den_window, sensor), clear_figure=True)
    st.pyplot(probability_realtime(fusion_window), clear_figure=True)
    st.pyplot(interval_plot(fusion_window), clear_figure=True)

    st.session_state.refresh_sec = refresh_sec
    if st.session_state.running and cursor >= total - 1:
        st.session_state.running = False


def history_page():
    st.subheader("历史泄漏时间段")
    st.caption("状态说明：ongoing 表示当前仍在报警、时间段会继续更新；closed 表示报警已经结束并归档。")
    if st.button("刷新历史记录"):
        st.rerun()
    events = read_events()
    if not events:
        st.info("暂无保存的泄漏事件。运行实时检测并触发报警后，这里会出现历史记录。")
        return
    show_all = st.checkbox("显示全部历史运行", value=False)
    if show_all:
        display_events = events
    else:
        current_cursor = int(st.session_state.get("cursor", 0))
        current_time = None
        if FUSION_PATH.exists():
            fusion_df = load_csv(FUSION_PATH)
            if len(fusion_df) > 0:
                current_cursor = int(np.clip(current_cursor, 0, len(fusion_df) - 1))
                current_time = fusion_df.iloc[current_cursor].get("time")

        display_events = []
        for item in events:
            event_start_idx = int(item.get("start_idx", -1))
            event_start_time = pd.to_datetime(item.get("start_time"), errors="coerce")
            before_cursor = event_start_idx >= 0 and event_start_idx <= current_cursor
            before_time = current_time is not None and not pd.isna(event_start_time) and event_start_time <= current_time
            if before_cursor or before_time:
                key = (int(item.get("start_idx", -1)), int(item.get("end_idx", -1)))
                existing_idx = None
                for idx, old in enumerate(display_events):
                    old_key = (int(old.get("start_idx", -1)), int(old.get("end_idx", -1)))
                    if old_key == key:
                        existing_idx = idx
                        break
                if existing_idx is None:
                    display_events.append(item)
                elif item.get("saved_at", "") > display_events[existing_idx].get("saved_at", ""):
                    display_events[existing_idx] = item

    if not display_events:
        st.info("当前实时检测进度之前还没有泄漏事件。继续点击实时检测页的“开始”，这里会随检测时间推进逐步出现。")
        return

    display_events = sorted(display_events, key=lambda item: item.get("saved_at", ""))

    table = pd.DataFrame(display_events)
    if "run_id" not in table.columns:
        table["run_id"] = "legacy"
    table["run_id"] = table["run_id"].fillna("legacy")
    if "status" not in table.columns:
        table["status"] = "closed"
    table["status"] = table["status"].fillna("closed")
    st.dataframe(
        table[
            [
                "event_id",
                "run_id",
                "status",
                "start_time",
                "end_time",
                "duration_windows",
                "max_fused_probability",
                "mean_fused_probability",
                "true_leak_ratio",
                "saved_at",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    event_ids = [item["event_id"] for item in display_events]
    selected = st.selectbox("选择事件", event_ids, index=len(event_ids) - 1)
    event = next(item for item in display_events if item["event_id"] == selected)

    st.markdown("#### 事件摘要")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("状态", event.get("status", "closed"))
    c2.metric("开始时间", str(event.get("start_time", "")))
    c3.metric("结束时间", str(event.get("end_time", "")))
    c4.metric("持续窗口", str(event.get("duration_windows", "")))
    c5, c6, c7 = st.columns(3)
    c5.metric("最大融合概率", f"{float(event.get('max_fused_probability', 0.0)):.4f}")
    c6.metric("平均融合概率", f"{float(event.get('mean_fused_probability', 0.0)):.4f}")
    c7.metric("真实泄漏占比", f"{float(event.get('true_leak_ratio', 0.0)):.4f}")

    with st.expander("保存文件路径"):
        files = event.get("files", {})
        path_df = pd.DataFrame(
            [{"类型": key, "路径": value} for key, value in files.items()]
        )
        st.dataframe(path_df, use_container_width=True, hide_index=True)

    fusion_path = Path(event["files"]["fusion_window"])
    raw_path = Path(event["files"]["raw_window"])
    den_path = Path(event["files"]["denoised_window"])
    if fusion_path.exists():
        fusion = load_csv(fusion_path)
        st.markdown("#### 事件模型判断结果")
        st.pyplot(probability_realtime(fusion), clear_figure=True)
        st.pyplot(interval_plot(fusion), clear_figure=True)
        st.dataframe(fusion, use_container_width=True)
    if raw_path.exists() and den_path.exists():
        raw = load_csv(DATA_PATH)
        den = load_csv(DENOISED_PATH)
        sensor = st.selectbox("事件降噪传感器", ["pressure1", "pressure2", "flow1", "flow2"], index=0)
        context_minutes = st.slider("泄漏段前后展示时间(min)", 1, 60, 10, step=1)
        st.pyplot(
            denoise_event_context_plot(raw, den, event, sensor, context_minutes=context_minutes),
            clear_figure=True,
        )


def overview_page(raw_df, den_df, fusion_df):
    st.subheader("系统总览")
    if METRICS_PATH.exists():
        metrics = load_json(METRICS_PATH)
        cols = st.columns(4)
        cols[0].metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
        cols[1].metric("Precision", f"{metrics.get('precision', 0):.4f}")
        cols[2].metric("Recall", f"{metrics.get('recall', 0):.4f}")
        cols[3].metric("F1", f"{metrics.get('f1', 0):.4f}")

    st.markdown(
        """
        该系统从已有测试数据中按窗口顺序回放，模拟实时接收数据。

        实时流程：
        1. 接收当前数据窗口；
        2. 展示加噪输入与降噪输出；
        3. 读取智能模型、压力机理模型、流量 STA/LTA 模型概率；
        4. 计算并展示 D-S 融合泄漏概率；
        5. 若融合结果判为泄漏，则记录泄漏时间段并保存对应数据。
        """
    )
    st.write("原始/加噪数据行数：", len(raw_df))
    st.write("降噪数据行数：", len(den_df))
    st.write("融合窗口数：", len(fusion_df))
    st.write("事件保存目录：", str(EVENT_DIR))


def main():
    css()
    st.title("实时管道泄漏检测系统")

    if not DATA_PATH.exists():
        st.error(f"加噪输入文件不存在：{DATA_PATH}")
        return
    if not DENOISED_PATH.exists():
        st.error(f"降噪文件不存在：{DENOISED_PATH}")
        return
    if not FUSION_PATH.exists():
        st.error(f"融合结果文件不存在：{FUSION_PATH}")
        return

    raw_df = load_csv(DATA_PATH)
    den_df = load_csv(DENOISED_PATH)
    fusion_df = load_csv(FUSION_PATH)
    ensure_event_dir()

    tabs = st.tabs(["系统总览", "实时检测", "历史泄漏段"])
    with tabs[0]:
        overview_page(raw_df, den_df, fusion_df)
    with tabs[1]:
        realtime_page(raw_df, den_df, fusion_df)
    with tabs[2]:
        history_page()

    if st.session_state.get("running", False):
        time.sleep(float(st.session_state.get("refresh_sec", 0.8)))
        st.rerun()


if __name__ == "__main__":
    main()
