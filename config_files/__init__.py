from .default_config import DefaultConfig
from .SEADATA_Config import Config as SEADATAConfig
from .SMALL_Config import Config as SMALLConfig
from .ZLZ_Config import Config as ZLZConfig
from .BN_Config import Config as BNConfig
from .BNPRO_Config import Config as BNPROConfig


def get_config(dataset_name: str):
    dataset_name = dataset_name.lower()
    if dataset_name == "small":
        return SMALLConfig()
    if dataset_name in {"sea", "seadata"}:
        return SEADATAConfig()
    if dataset_name in {"bn", "binnan"}:
        return BNConfig()
    if dataset_name in {"bnpro", "binnanpro"}:
        return BNPROConfig()
    if dataset_name in {"zlz", "zlg87", "zlz11x21"}:
        return ZLZConfig()
    return DefaultConfig()
