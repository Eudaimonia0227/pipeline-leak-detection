import torch.nn as nn

from ..blocks.mfcab import ResidualBlock


class Flatten(nn.Module):
    def __init__(self, out_features):
        super().__init__()
        self.output_dim = out_features

    def forward(self, x):
        return x.view(-1, self.output_dim)


class MFCANN(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        intra_reduction_radio=1,
        inter_reduction_radio=4,
        n_filters=32,
        kernel_sizes=None,
        bottleneck_channels=32,
        activation=nn.ReLU(),
        device=None,
    ):
        super().__init__()
        if kernel_sizes is None:
            kernel_sizes = [10, 20, 40]

        self.residual1 = ResidualBlock(
            in_channels=in_channels,
            n_filters=n_filters,
            kernel_sizes=kernel_sizes,
            bottleneck_channels=bottleneck_channels,
            intra_reduction_radio=intra_reduction_radio,
            inter_reduction_radio=inter_reduction_radio,
            activation=activation,
            device=device,
        )
        self.residual2 = ResidualBlock(
            in_channels=n_filters * 5,
            n_filters=n_filters,
            kernel_sizes=kernel_sizes,
            bottleneck_channels=bottleneck_channels,
            intra_reduction_radio=intra_reduction_radio,
            inter_reduction_radio=inter_reduction_radio,
            activation=activation,
            device=device,
        )
        self.classes_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(output_size=1),
            Flatten(out_features=n_filters * 5),
        )
        self.logits = nn.Linear(in_features=5 * n_filters, out_features=out_channels)
        self.rebuild_head = nn.Conv1d(in_channels=5 * n_filters, out_channels=in_channels, kernel_size=1)

    def forward(self, x):
        x = self.residual1(x)
        x = self.residual2(x)
        output = self.logits(self.classes_head(x))
        _ = self.rebuild_head(x)
        return output, x
