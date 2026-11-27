"""U-Net classique (double conv + BatchNorm), meme interface que SegFormer : model(pixel_values=x).logits"""
from types import SimpleNamespace
import torch
import torch.nn as nn


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch, n_classes=2, base=32, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([block(in_ch, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(depth)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(depth)])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in range(depth)])
        self.head = nn.Conv2d(ch[0], n_classes, 1)

    def forward(self, pixel_values):
        x, skips = pixel_values, []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < len(self.enc) - 1:
                skips.append(x); x = self.pool(x)
        for i in reversed(range(len(self.up))):
            x = self.up[i](x)
            x = self.dec[i](torch.cat([x, skips[i]], 1))
        return SimpleNamespace(logits=self.head(x))


if __name__ == "__main__":
    for b in (32, 64):
        m = UNet(22, 2, b)
        print("base", b, sum(p.numel() for p in m.parameters()) / 1e6, "M params",
              m(pixel_values=torch.randn(2, 22, 128, 128)).logits.shape)
