import torch
import torch.nn as nn

from .attention import InterModuleAttention, IntraModuleAttention


def pass_through(x):
    return x


class MFCAB(nn.Module):
    def __init__(
        self,
        in_channels,
        n_filters,
        intra_reduction_radio,
        inter_reduction_radio,
        kernel_sizes=None,
        bottleneck_channels=32,
        activation=nn.ReLU(),
        device=None,
    ):
        super().__init__()
        if kernel_sizes is None:
            kernel_sizes = [10, 20, 40]

        self.n_filters = n_filters

        if in_channels > 1:
            self.bottleneck = nn.Conv1d(
                in_channels=in_channels,
                out_channels=bottleneck_channels,
                kernel_size=1,
                stride=1,
                bias=False,
            )
        else:
            self.bottleneck = pass_through
            bottleneck_channels = 1

        self.conv_from_bottleneck_1 = nn.Conv1d(
            in_channels=bottleneck_channels,
            out_channels=n_filters,
            kernel_size=kernel_sizes[0],
            stride=1,
            padding=kernel_sizes[0] // 2,
            bias=False,
        )
        self.conv_from_bottleneck_2 = nn.Conv1d(
            in_channels=bottleneck_channels,
            out_channels=n_filters,
            kernel_size=kernel_sizes[1],
            stride=1,
            padding=kernel_sizes[1] // 2,
            bias=False,
        )
        self.conv_from_bottleneck_3 = nn.Conv1d(
            in_channels=bottleneck_channels,
            out_channels=n_filters,
            kernel_size=kernel_sizes[2],
            stride=1,
            padding=kernel_sizes[2] // 2,
            bias=False,
        )

        self.max_pool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.avg_pool = nn.AvgPool1d(kernel_size=3, stride=1, padding=1)

        self.conv_from_maxpool = nn.Conv1d(
            in_channels=in_channels,
            out_channels=n_filters,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.conv_from_avgpool = nn.Conv1d(
            in_channels=in_channels,
            out_channels=n_filters,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )

        self.batch_norm = nn.BatchNorm1d(num_features=5 * n_filters)
        self.activation = activation

        self.intra_module_attention1 = IntraModuleAttention(n_filters, reduction_ratio=intra_reduction_radio)
        self.intra_module_attention2 = IntraModuleAttention(n_filters, reduction_ratio=intra_reduction_radio)
        self.intra_module_attention3 = IntraModuleAttention(n_filters, reduction_ratio=intra_reduction_radio)
        self.intra_module_attention4 = IntraModuleAttention(n_filters, reduction_ratio=intra_reduction_radio)
        self.intra_module_attention5 = IntraModuleAttention(n_filters, reduction_ratio=intra_reduction_radio)

        self.inter_module_attention = InterModuleAttention(
            module_num=5,
            in_channels=n_filters,
            reduction_ratio=inter_reduction_radio,
        )

    def forward(self, x):
        z_bottleneck = self.bottleneck(x)
        z_maxpool = self.max_pool(x)
        z_avgpool = self.avg_pool(x)

        z1 = self.conv_from_bottleneck_1(z_bottleneck)
        z2 = self.conv_from_bottleneck_2(z_bottleneck)
        z3 = self.conv_from_bottleneck_3(z_bottleneck)
        z4 = self.conv_from_maxpool(z_maxpool)
        z5 = self.conv_from_avgpool(z_avgpool)

        z = torch.cat([z1, z2, z3, z4, z5], axis=1)
        z = self.batch_norm(z)
        z = self.activation(z)

        split_tensors = torch.split(z, split_size_or_sections=[self.n_filters] * 5, dim=1)
        z1, z2, z3, z4, z5 = split_tensors

        z_list = [z1, z2, z3, z4, z5]
        output_vector = self.inter_module_attention(z_list)

        z1 = self.intra_module_attention1(z1)
        z2 = self.intra_module_attention2(z2)
        z3 = self.intra_module_attention3(z3)
        z4 = self.intra_module_attention4(z4)
        z5 = self.intra_module_attention5(z5)

        stacked_z = torch.stack([z1, z2, z3, z4, z5], dim=1)
        stacked_z = stacked_z * output_vector

        z1 = stacked_z[:, 0]
        z2 = stacked_z[:, 1]
        z3 = stacked_z[:, 2]
        z4 = stacked_z[:, 3]
        z5 = stacked_z[:, 4]

        z = torch.cat([z1, z2, z3, z4, z5], axis=1)
        return z


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        intra_reduction_radio,
        inter_reduction_radio,
        n_filters=32,
        kernel_sizes=None,
        bottleneck_channels=32,
        activation=nn.ReLU(),
        device=None,
    ):
        super().__init__()
        if kernel_sizes is None:
            kernel_sizes = [10, 20, 40]

        self.activation = activation

        self.mfcab_1 = MFCAB(
            in_channels=in_channels,
            n_filters=n_filters,
            intra_reduction_radio=intra_reduction_radio,
            inter_reduction_radio=inter_reduction_radio,
            kernel_sizes=kernel_sizes,
            bottleneck_channels=bottleneck_channels,
            activation=activation,
            device=device,
        )
        self.mfcab_2 = MFCAB(
            in_channels=5 * n_filters,
            n_filters=n_filters,
            intra_reduction_radio=intra_reduction_radio,
            inter_reduction_radio=inter_reduction_radio,
            kernel_sizes=kernel_sizes,
            bottleneck_channels=bottleneck_channels,
            activation=activation,
            device=device,
        )
        self.mfcab_3 = MFCAB(
            in_channels=5 * n_filters,
            n_filters=n_filters,
            intra_reduction_radio=intra_reduction_radio,
            inter_reduction_radio=inter_reduction_radio,
            kernel_sizes=kernel_sizes,
            bottleneck_channels=bottleneck_channels,
            activation=activation,
            device=device,
        )

        self.residual = nn.Sequential(
            nn.Conv1d(
                in_channels=in_channels,
                out_channels=5 * n_filters,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
            nn.BatchNorm1d(num_features=5 * n_filters),
        )

    def forward(self, x):
        z = self.mfcab_1(x)
        z = self.mfcab_2(z)
        z = self.mfcab_3(z)
        z = z + self.residual(x)
        z = self.activation(z)
        return z
