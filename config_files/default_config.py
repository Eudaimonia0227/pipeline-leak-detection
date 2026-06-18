from dataclasses import dataclass, field


@dataclass
class AugmentationConfig:
    jitter_scale_ratio: float = 1.1
    jitter_ratio: float = 0.8
    max_seg: int = 8


@dataclass
class DefaultConfig:
    # training configs
    num_epoch: int = 20

    # model configs
    in_channels: int = 4
    out_channels: int = 2

    # dataset configs
    train_ratio: float = 0.4
    seq_len: int = 1000
    batch_size: int = 16

    # optimizer parameters
    beta1: float = 0.9
    beta2: float = 0.99
    lr: float = 3e-4

    # runtime configs
    data_path: str = "./Data/small_data_60.npz"
    x_key: str = "x_train"
    y_key: str = "y_train"

    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
