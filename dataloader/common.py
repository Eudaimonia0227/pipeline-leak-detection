from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


def standardize_series(x: np.ndarray, channel_dim: int) -> np.ndarray:
    x = x.reshape(-1, channel_dim)
    scaler = StandardScaler()
    x = scaler.fit_transform(x)
    return x


def split_train_val_test(
    total: int,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    split_mode: str = "random",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    train_size = int(train_ratio * total)
    val_size = int(val_ratio * total)

    if split_mode == "sequential":
        indices = torch.arange(total)
    else:
        indices = torch.randperm(total)

    train_idx = indices[:train_size]
    val_idx = indices[train_size:train_size + val_size]
    test_idx = indices[train_size + val_size:]
    return train_idx, val_idx, test_idx


def sub_sample_train(x_train: np.ndarray, y_train: np.ndarray, keep_ratio: float):
    num_samples = len(x_train)
    indices = np.arange(num_samples)
    np.random.shuffle(indices)
    num_keep = int(num_samples * keep_ratio)
    keep_indices = indices[:num_keep]
    return x_train[keep_indices], np.array(y_train)[keep_indices]


def resolve_data_files(data_path: str, suffixes: Sequence[str] = (".csv",)) -> List[Path]:
    path = Path(data_path)
    if path.is_file():
        return [path]
    if path.is_dir():
        files = [file for file in sorted(path.iterdir()) if file.suffix.lower() in suffixes]
        if files:
            return files
    raise FileNotFoundError(f"No supported data files found under: {data_path}")


def infer_feature_columns(
    columns: Sequence[str],
    feature_columns: Sequence[str] = None,
    label_column: str = "label",
    time_column: str = "time",
) -> List[str]:
    if feature_columns:
        return list(feature_columns)
    return [column for column in columns if column not in {label_column, time_column}]


def add_engineered_features(frame: pd.DataFrame, feature_columns: Sequence[str]) -> Tuple[pd.DataFrame, List[str]]:
    frame = frame.copy()
    feature_columns = list(feature_columns)

    numeric = {}
    for col in feature_columns:
        if col in frame.columns:
            numeric[col] = pd.to_numeric(frame[col], errors="coerce")

    new_columns = []
    if "pressure1" in numeric and "pressure2" in numeric:
        frame["pressure_diff"] = numeric["pressure1"] - numeric["pressure2"]
        frame["pressure_sum"] = numeric["pressure1"] + numeric["pressure2"]
        new_columns.extend(["pressure_diff", "pressure_sum"])

    if "flow1" in numeric and "flow2" in numeric:
        frame["flow_diff"] = numeric["flow1"] - numeric["flow2"]
        frame["flow_sum"] = numeric["flow1"] + numeric["flow2"]
        new_columns.extend(["flow_diff", "flow_sum"])

    for col, values in numeric.items():
        slope_col = f"{col}_slope"
        mean_col = f"{col}_roll_mean"
        std_col = f"{col}_roll_std"
        frame[slope_col] = values.diff().fillna(0.0)
        frame[mean_col] = values.rolling(window=10, min_periods=1).mean()
        frame[std_col] = values.rolling(window=10, min_periods=1).std().fillna(0.0)
        new_columns.extend([slope_col, mean_col, std_col])

    return frame, feature_columns + new_columns


def encode_labels(labels: Sequence) -> np.ndarray:
    if len(labels) == 0:
        return np.array([], dtype=np.int64)
    if pd.api.types.is_numeric_dtype(labels):
        return np.asarray(labels, dtype=np.int64)
    return pd.Categorical(labels).codes.astype(np.int64)


def build_fixed_windows(
    features: np.ndarray,
    labels: np.ndarray,
    seq_len: int,
    stride: int,
    label_strategy: str = "pure",
    time_values: Sequence = None,
    source_name: str = "",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    windows = []
    window_labels = []
    meta_source = []
    meta_start_idx = []
    meta_end_idx = []
    meta_start_time = []
    meta_end_time = []

    for start in range(0, len(features) - seq_len + 1, stride):
        end = start + seq_len
        feature_window = features[start:end]
        label_window = labels[start:end]

        if label_strategy == "pure":
            if not np.all(label_window == label_window[0]):
                continue
            window_label = label_window[0]
        elif label_strategy == "last":
            window_label = label_window[-1]
        elif label_strategy == "majority":
            values, counts = np.unique(label_window, return_counts=True)
            window_label = values[np.argmax(counts)]
        else:
            raise ValueError(f"Unsupported window label strategy: {label_strategy}")

        windows.append(feature_window)
        window_labels.append(window_label)
        meta_source.append(source_name)
        meta_start_idx.append(start)
        meta_end_idx.append(end - 1)
        if time_values is not None:
            meta_start_time.append(str(time_values[start]))
            meta_end_time.append(str(time_values[end - 1]))
        else:
            meta_start_time.append("")
            meta_end_time.append("")

    if not windows:
        raise ValueError(
            "No valid windows were generated. Check seq_len/stride or try a different label strategy."
        )

    meta = {
        "source_file": np.asarray(meta_source),
        "start_idx": np.asarray(meta_start_idx, dtype=np.int64),
        "end_idx": np.asarray(meta_end_idx, dtype=np.int64),
        "start_time": np.asarray(meta_start_time),
        "end_time": np.asarray(meta_end_time),
    }

    return np.asarray(windows, dtype=np.float32), np.asarray(window_labels, dtype=np.int64), meta


def merge_window_metadata(metadata_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    if not metadata_list:
        return {}
    keys = metadata_list[0].keys()
    return {key: np.concatenate([item[key] for item in metadata_list], axis=0) for key in keys}


def subset_window_metadata(metadata: Dict[str, np.ndarray], indices) -> Dict[str, np.ndarray]:
    if not metadata:
        return {}
    index_array = indices.cpu().numpy() if hasattr(indices, "cpu") else np.asarray(indices)
    return {key: value[index_array] for key, value in metadata.items()}


def load_windowed_csv_dataset(config, return_metadata: bool = False):
    data_files = resolve_data_files(config.data_path, suffixes=(".csv",))
    seq_len = int(config.seq_len)
    stride = int(getattr(config, "window_stride", seq_len))
    label_column = getattr(config, "label_column", "label")
    time_column = getattr(config, "time_column", "time")
    feature_columns = getattr(config, "feature_columns", None)
    label_strategy = getattr(config, "window_label_strategy", "pure")
    use_engineered_features = bool(getattr(config, "use_engineered_features", False))

    all_windows = []
    all_labels = []
    all_metadata = []

    for data_file in data_files:
        frame = pd.read_csv(data_file)
        frame = frame.dropna()
        parsed_time_values = None

        if time_column in frame.columns:
            time_values = pd.to_datetime(frame[time_column], errors="coerce")
            if time_values.notna().all():
                frame = frame.assign(**{time_column: time_values}).sort_values(time_column).reset_index(drop=True)
                parsed_time_values = frame[time_column].astype(str).to_numpy()

        selected_features = infer_feature_columns(
            columns=frame.columns,
            feature_columns=feature_columns,
            label_column=label_column,
            time_column=time_column,
        )
        if not selected_features:
            raise ValueError(f"No feature columns available for {data_file}")

        if use_engineered_features:
            frame, selected_features = add_engineered_features(frame, selected_features)

        feature_frame = frame[selected_features].apply(pd.to_numeric, errors="coerce")
        label_series = frame[label_column]
        valid_mask = feature_frame.notna().all(axis=1) & label_series.notna()
        feature_frame = feature_frame.loc[valid_mask]
        label_series = label_series.loc[valid_mask]

        features = feature_frame.to_numpy(dtype=np.float32)
        labels = encode_labels(label_series)

        windows, window_labels, metadata = build_fixed_windows(
            features=features,
            labels=labels,
            seq_len=seq_len,
            stride=stride,
            label_strategy=label_strategy,
            time_values=parsed_time_values,
            source_name=data_file.name,
        )
        all_windows.append(windows)
        all_labels.append(window_labels)
        all_metadata.append(metadata)

    x = np.concatenate(all_windows, axis=0)
    y = np.concatenate(all_labels, axis=0)
    x = standardize_series(x, x.shape[-1]).reshape(-1, seq_len, x.shape[-1]).astype(np.float32)
    if return_metadata:
        return x, y, merge_window_metadata(all_metadata)
    return x, y
