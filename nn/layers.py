import torch
import torch.nn as nn
import torch.nn.functional as F

class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels, rates=[1, 2, 4, 8]):
        super(ASPP, self).__init__()
        self.rates = rates
        self.convs = []
        for rate in rates:
            self.convs.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    padding="same",
                    dilation=rate,
                )
            )
        self.convs = nn.ModuleList(self.convs)
        # Output convolution
        self.out_conv = nn.Conv2d(
            out_channels * len(self.rates), out_channels, kernel_size=1
        )

    def forward(self, x):
        # Atrous convolutions
        out = [conv(x) for conv in self.convs]
        # Concatenate
        out = torch.cat(out, dim=1)
        # Output convolution
        out = self.out_conv(out)
        return out


class CropLayer(nn.Module):
    def __init__(self, top, bottom, left, right):
        super(CropLayer, self).__init__()
        self.top = top
        self.bottom = bottom
        self.left = left
        self.right = right

    def forward(self, x):
        return x[:, :, self.top : self.bottom, self.left : self.right]
