#!/usr/bin/env python3
"""Export megvii-research/NAFNet (MIT) weights to ONNX at a fixed tile
size, for tools/fetch_models.sh. The architecture is NAFNet_arch.py's,
written out here so no basicsr is needed; the checkpoint is loaded with
weights_only=True (tensors only, no pickled code).

    export_nafnet.py weights.pth width out.onnx tile

Needs torch (the CPU build is enough) and onnx.
"""
import sys, torch, torch.nn as nn


class LayerNorm2d(nn.Module):
    def __init__(s, c, eps=1e-6):
        super().__init__()
        s.weight = nn.Parameter(torch.ones(c))
        s.bias = nn.Parameter(torch.zeros(c))
        s.eps = eps

    def forward(s, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + s.eps).sqrt()
        return s.weight.view(1, -1, 1, 1) * y + s.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    def forward(s, x):
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    def __init__(s, c, dw=2, ffn=2):
        super().__init__()
        d = c * dw
        s.conv1 = nn.Conv2d(c, d, 1)
        s.conv2 = nn.Conv2d(d, d, 3, padding=1, groups=d)
        s.conv3 = nn.Conv2d(d // 2, c, 1)
        s.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(d // 2, d // 2, 1))
        s.sg = SimpleGate()
        f = ffn * c
        s.conv4 = nn.Conv2d(c, f, 1)
        s.conv5 = nn.Conv2d(f // 2, c, 1)
        s.norm1 = LayerNorm2d(c)
        s.norm2 = LayerNorm2d(c)
        s.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        s.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(s, inp):
        x = s.sg(s.conv2(s.conv1(s.norm1(inp))))
        x = s.conv3(x * s.sca(x))
        y = inp + x * s.beta
        x = s.conv5(s.sg(s.conv4(s.norm2(y))))
        return y + x * s.gamma


class NAFNet(nn.Module):
    def __init__(s, width, mid=1, enc=(1, 1, 1, 28), dec=(1, 1, 1, 1)):
        super().__init__()
        s.intro = nn.Conv2d(3, width, 3, padding=1)
        s.ending = nn.Conv2d(width, 3, 3, padding=1)
        s.encoders, s.decoders = nn.ModuleList(), nn.ModuleList()
        s.ups, s.downs = nn.ModuleList(), nn.ModuleList()
        c = width
        for n in enc:
            s.encoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
            s.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            c *= 2
        s.middle_blks = nn.Sequential(*[NAFBlock(c) for _ in range(mid)])
        for n in dec:
            s.ups.append(nn.Sequential(nn.Conv2d(c, c * 2, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            s.decoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))

    def forward(s, inp):
        x = s.intro(inp)
        skips = []
        for e, d in zip(s.encoders, s.downs):
            x = e(x)
            skips.append(x)
            x = d(x)
        x = s.middle_blks(x)
        for dcd, up, sk in zip(s.decoders, s.ups, skips[::-1]):
            x = dcd(up(x) + sk)
        return s.ending(x) + inp


pth, width, out, tile = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
sd = torch.load(pth, map_location="cpu", weights_only=True)
sd = sd.get("params", sd)
m = NAFNet(width).eval()
m.load_state_dict(sd, strict=True)
x = torch.rand(1, 3, tile, tile)
torch.onnx.export(m, x, out, input_names=["input"], output_names=["output"],
                  opset_version=17, dynamo=False)
print("ok", out)
