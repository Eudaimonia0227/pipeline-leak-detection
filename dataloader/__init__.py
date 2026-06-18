from .SMALL_Loader import data_generator as small_data_generator
from .SEADATA_Loader import data_generator as seadata_data_generator
from .ZLZ_Loader import data_generator as zlz_data_generator


def get_data_generator(dataset_name: str):
    dataset_name = dataset_name.lower()
    if dataset_name == "small":
        return small_data_generator
    if dataset_name in {"sea", "seadata"}:
        return seadata_data_generator
    if dataset_name in {"zlz", "zlg87", "zlz11x21", "bn", "binnan", "bnpro", "binnanpro"}:
        return zlz_data_generator
    raise ValueError(
        f"Unsupported dataset: {dataset_name}. Available: small, sea, seadata, zlz, zlg87, zlz11x21, bn, binnan, bnpro, binnanpro"
    )
