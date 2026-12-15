import torch
from torch import nn
import torch.nn.functional as F


class ResConvBlock(nn.Module):
    """Two-layer residual convolution block with InstanceNorm and LeakyReLU."""

    def __init__(self, in_ch: int, out_ch: int, dim: int):
        super().__init__()
        Conv = nn.Conv2d if dim == 2 else nn.Conv3d
        Norm = nn.InstanceNorm2d if dim == 2 else nn.InstanceNorm3d
        self.conv = nn.Sequential(
            Conv(in_ch, out_ch, 3, padding=1, bias=False),
            Norm(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            Conv(out_ch, out_ch, 3, padding=1, bias=False),
            Norm(out_ch, affine=True),
        )
        self.skip = (
            nn.Sequential(Conv(in_ch, out_ch, 1, bias=False), Norm(out_ch, affine=True))
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class UNet(nn.Module):
    """4-stage residual U-Net with InstanceNorm and trilinear/bilinear upsampling."""

    def __init__(self, dim: int = 2, base: int = 24, out_ch: int = 2):
        super().__init__()
        self.dim = dim
        self.base = base
        self.out_ch = out_ch
        Conv = nn.Conv2d if dim == 2 else nn.Conv3d
        Pool = nn.MaxPool2d if dim == 2 else nn.MaxPool3d
        self.up_mode = "bilinear" if dim == 2 else "trilinear"

        self.pool = Pool(2)
        self.e1 = ResConvBlock(1, base, dim)
        self.e2 = ResConvBlock(base, base * 2, dim)
        self.e3 = ResConvBlock(base * 2, base * 4, dim)
        self.e4 = ResConvBlock(base * 4, base * 8, dim)
        self.bottleneck = ResConvBlock(base * 8, base * 16, dim)

        self.d4 = ResConvBlock(base * 16 + base * 8, base * 8, dim)
        self.d3 = ResConvBlock(base * 8 + base * 4, base * 4, dim)
        self.d2 = ResConvBlock(base * 4 + base * 2, base * 2, dim)
        self.d1 = ResConvBlock(base * 2 + base, base, dim)
        self.head = Conv(base, out_ch, 1)

    def _up_cat(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[2:], mode=self.up_mode, align_corners=False)
        return torch.cat((up, skip), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original = x.shape[2:]
        pads = []
        for n in reversed(original):
            extra = (16 - (n % 16)) % 16
            pads.extend([0, extra])
        if any(pads):
            x = F.pad(x, pads)

        a = self.e1(x)
        b = self.e2(self.pool(a))
        c = self.e3(self.pool(b))
        d = self.e4(self.pool(c))
        z = self.bottleneck(self.pool(d))

        z = self.d4(self._up_cat(z, d))
        z = self.d3(self._up_cat(z, c))
        z = self.d2(self._up_cat(z, b))
        z = self.d1(self._up_cat(z, a))
        logits = self.head(z)
        slices = tuple(slice(0, n) for n in original)
        return logits[(slice(None), slice(None), *slices)]
