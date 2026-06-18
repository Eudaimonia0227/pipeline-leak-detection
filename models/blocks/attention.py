import torch
import torch.nn as nn

from .covariance import CovpoolLayer


class IntraModuleAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=1):
        super().__init__()
        hidden_channels = max(1, in_channels // reduction_ratio)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, in_channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        y = torch.mean(x, dim=2)
        y = self.fc(y)
        y = y.unsqueeze(2)
        return x * y


class InterModuleAttention(nn.Module):
    def __init__(self, module_num, in_channels, reduction_ratio=4):
        super().__init__()
        hidden_channels = max(1, in_channels // reduction_ratio)
        self.conv_list = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=hidden_channels,
                    kernel_size=1,
                    stride=1,
                    bias=False,
                )
                for _ in range(module_num)
            ]
        )

        self.covmat_dim = module_num
        self.row_bn = nn.BatchNorm2d(self.covmat_dim)
        self.row_conv_group = nn.Conv2d(
            self.covmat_dim,
            4 * self.covmat_dim,
            kernel_size=(self.covmat_dim, 1),
            groups=self.covmat_dim,
            bias=True,
        )
        self.fc_adapt_channels = nn.Conv2d(
            4 * self.covmat_dim,
            self.covmat_dim,
            kernel_size=1,
            groups=1,
            bias=True,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, module_tensors):
        projected = [conv(module_tensors[idx]) for idx, conv in enumerate(self.conv_list)]
        stacked = torch.stack(projected, dim=1)

        out = CovpoolLayer(stacked)
        out = out.view(out.size(0), out.size(1), out.size(2), 1).contiguous()
        out = self.row_bn(out)
        out = self.row_conv_group(out)
        out = self.fc_adapt_channels(out)
        out = self.sigmoid(out)
        return out
