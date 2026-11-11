#!/usr/bin/env python3
"""Export the detail models of AI Upscale to ONNX, for tools/fetch_models.sh:

    export_restore.py esrgan RealESRGAN_x4plus.pth out.onnx tile
        Real-ESRGAN x4plus (BSD-3, xinntao/Real-ESRGAN): RRDBNet, 23 blocks,
        a fixed tile x tile RGB input in 0..1, 4x output
    export_restore.py gfpgan GFPGANv1.4.pth out.onnx
        GFPGAN v1.4 (Apache-2.0, TencentARC/GFPGAN): GFPGANv1Clean at 512,
        an aligned face in -1..1 RGB, the restored face in -1..1

The architectures are written out here (after basicsr's rrdbnet_arch.py and
GFPGAN's gfpganv1_clean_arch.py / stylegan2_clean_arch.py) so neither
basicsr nor gfpgan is needed. The StyleGAN2 decoder's modulated
convolutions -- weights computed from the style at run time -- are
rewritten for batch 1 as a fixed convolution of the input scaled by the
style, times the demodulation per output channel: the same numbers, but a
graph of plain Conv that MNN runs. The decoder's noise is the stored
noise (GFPGAN's randomize_noise=False), so a face always comes out the
same. Checkpoints are loaded with weights_only=True (tensors only).

Needs torch (the CPU build is enough) and onnx.
"""
import math, sys
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- Real-ESRGAN x4plus ----------------


class RDB(nn.Module):
    def __init__(s, nf=64, gc=32):
        super().__init__()
        s.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        s.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        s.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        s.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        s.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)

    def forward(s, x):
        a = lambda t: F.leaky_relu(t, 0.2)
        x1 = a(s.conv1(x))
        x2 = a(s.conv2(torch.cat((x, x1), 1)))
        x3 = a(s.conv3(torch.cat((x, x1, x2), 1)))
        x4 = a(s.conv4(torch.cat((x, x1, x2, x3), 1)))
        return s.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x


class RRDB(nn.Module):
    def __init__(s, nf):
        super().__init__()
        s.rdb1, s.rdb2, s.rdb3 = RDB(nf), RDB(nf), RDB(nf)

    def forward(s, x):
        return s.rdb3(s.rdb2(s.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(s, nf=64, nb=23):
        super().__init__()
        s.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        s.body = nn.Sequential(*[RRDB(nf) for _ in range(nb)])
        s.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        s.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        s.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        s.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        s.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)

    def forward(s, x):
        a = lambda t: F.leaky_relu(t, 0.2)
        f = s.conv_first(x)
        f = f + s.conv_body(s.body(f))
        f = a(s.conv_up1(F.interpolate(f, scale_factor=2, mode='nearest')))
        f = a(s.conv_up2(F.interpolate(f, scale_factor=2, mode='nearest')))
        return s.conv_last(a(s.conv_hr(f)))


# ---------------- GFPGAN v1.4 (GFPGANv1Clean) ----------------


class ModConv(nn.Module):
    """StyleGAN2's modulated conv for batch 1 without run-time weights."""

    def __init__(s, cin, cout, k, nsf, demod=True, mode=None):
        super().__init__()
        s.modulation = nn.Linear(nsf, cin)
        s.weight = nn.Parameter(torch.zeros(1, cout, cin, k, k))
        s.demod, s.mode, s.pad = demod, mode, k // 2

    def forward(s, x, style):
        st = s.modulation(style)                       # (1, cin)
        w = s.weight[0]                                # (cout, cin, k, k)
        if s.mode == 'upsample':
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        out = F.conv2d(x * st.view(1, -1, 1, 1), w, padding=s.pad)
        if s.demod:
            w2 = w.pow(2).sum([2, 3])                  # (cout, cin)
            d = torch.rsqrt(st.pow(2) @ w2.t() + 1e-8)  # (1, cout)
            out = out * d.view(1, -1, 1, 1)
        return out


class StyleConv(nn.Module):
    def __init__(s, cin, cout, k, nsf, mode=None):
        super().__init__()
        s.modulated_conv = ModConv(cin, cout, k, nsf, True, mode)
        s.weight = nn.Parameter(torch.zeros(1))
        s.bias = nn.Parameter(torch.zeros(1, cout, 1, 1))

    def forward(s, x, style, noise):
        out = s.modulated_conv(x, style) * 2**0.5
        out = out + s.weight * noise + s.bias
        return F.leaky_relu(out, 0.2)


class ToRGB(nn.Module):
    def __init__(s, cin, nsf, up=True):
        super().__init__()
        s.up = up
        s.modulated_conv = ModConv(cin, 3, 1, nsf, False)
        s.bias = nn.Parameter(torch.zeros(1, 3, 1, 1))

    def forward(s, x, style, skip=None):
        out = s.modulated_conv(x, style) + s.bias
        if skip is not None:
            if s.up:
                skip = F.interpolate(skip, scale_factor=2, mode='bilinear', align_corners=False)
            out = out + skip
        return out


class ConstantInput(nn.Module):
    def __init__(s, c, size):
        super().__init__()
        s.weight = nn.Parameter(torch.zeros(1, c, size, size))


class StyleGAN2CSFT(nn.Module):
    def __init__(s, size=512, nsf=512, nmlp=8, cm=2):
        super().__init__()
        ch = {4: 512, 8: 512, 16: 512, 32: 512, 64: 256 * cm, 128: 128 * cm, 256: 64 * cm,
              512: 32 * cm}
        layers = [nn.Identity()]
        for _ in range(nmlp):
            layers += [nn.Linear(nsf, nsf), nn.LeakyReLU(0.2)]
        s.style_mlp = nn.Sequential(*layers)  # unused: GFPGAN's input is latent
        s.constant_input = ConstantInput(ch[4], 4)
        s.style_conv1 = StyleConv(ch[4], ch[4], 3, nsf)
        s.to_rgb1 = ToRGB(ch[4], nsf, up=False)
        s.log_size = int(math.log(size, 2))
        s.num_layers = (s.log_size - 2) * 2 + 1
        s.style_convs, s.to_rgbs = nn.ModuleList(), nn.ModuleList()
        s.noises = nn.Module()
        for i in range(s.num_layers):
            r = 2**((i + 5) // 2)
            s.noises.register_buffer(f'noise{i}', torch.zeros(1, 1, r, r))
        cin = ch[4]
        for i in range(3, s.log_size + 1):
            c = ch[2**i]
            s.style_convs.append(StyleConv(cin, c, 3, nsf, 'upsample'))
            s.style_convs.append(StyleConv(c, c, 3, nsf))
            s.to_rgbs.append(ToRGB(c, nsf))
            cin = c

    def forward(s, latent, conds):
        noise = [getattr(s.noises, f'noise{i}') for i in range(s.num_layers)]
        out = s.constant_input.weight
        out = s.style_conv1(out, latent[:, 0], noise[0])
        skip = s.to_rgb1(out, latent[:, 1])
        i = 1
        for c1, c2, n1, n2, rgb in zip(s.style_convs[::2], s.style_convs[1::2], noise[1::2],
                                       noise[2::2], s.to_rgbs):
            out = c1(out, latent[:, i], n1)
            if i < len(conds):  # SFT on half of the channels
                a, b = torch.split(out, out.size(1) // 2, dim=1)
                out = torch.cat([a, b * conds[i - 1] + conds[i]], dim=1)
            out = c2(out, latent[:, i + 1], n2)
            skip = rgb(out, latent[:, i + 2], skip)
            i += 2
        return skip


class ResBlock(nn.Module):
    def __init__(s, cin, cout, mode):
        super().__init__()
        s.conv1 = nn.Conv2d(cin, cin, 3, 1, 1)
        s.conv2 = nn.Conv2d(cin, cout, 3, 1, 1)
        s.skip = nn.Conv2d(cin, cout, 1, bias=False)
        s.f = 0.5 if mode == 'down' else 2.0

    def forward(s, x):
        out = F.leaky_relu(s.conv1(x), 0.2)
        out = F.interpolate(out, scale_factor=s.f, mode='bilinear', align_corners=False)
        out = F.leaky_relu(s.conv2(out), 0.2)
        x = F.interpolate(x, scale_factor=s.f, mode='bilinear', align_corners=False)
        return out + s.skip(x)


class GFPGAN(nn.Module):
    def __init__(s, size=512, nsf=512, cm=2):
        super().__init__()
        u = 0.5
        ch = {4: int(512 * u), 8: int(512 * u), 16: int(512 * u), 32: int(512 * u),
              64: int(256 * cm * u), 128: int(128 * cm * u), 256: int(64 * cm * u),
              512: int(32 * cm * u)}
        s.log_size = int(math.log(size, 2))
        s.nsf = nsf
        s.conv_body_first = nn.Conv2d(3, ch[size], 1)
        cin = ch[size]
        s.conv_body_down = nn.ModuleList()
        for i in range(s.log_size, 2, -1):
            s.conv_body_down.append(ResBlock(cin, ch[2**(i - 1)], 'down'))
            cin = ch[2**(i - 1)]
        s.final_conv = nn.Conv2d(cin, ch[4], 3, 1, 1)
        cin = ch[4]
        s.conv_body_up = nn.ModuleList()
        for i in range(3, s.log_size + 1):
            s.conv_body_up.append(ResBlock(cin, ch[2**i], 'up'))
            cin = ch[2**i]
        s.toRGB = nn.ModuleList([nn.Conv2d(ch[2**i], 3, 1) for i in range(3, s.log_size + 1)])
        s.final_linear = nn.Linear(ch[4] * 16, (s.log_size * 2 - 2) * nsf)
        s.stylegan_decoder = StyleGAN2CSFT(size, nsf, 8, cm)
        s.condition_scale, s.condition_shift = nn.ModuleList(), nn.ModuleList()
        for i in range(3, s.log_size + 1):
            c = ch[2**i]
            for m in (s.condition_scale, s.condition_shift):
                m.append(nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.LeakyReLU(0.2),
                                       nn.Conv2d(c, c, 3, 1, 1)))

    def forward(s, x):
        skips, conds = [], []
        f = F.leaky_relu(s.conv_body_first(x), 0.2)
        for i in range(s.log_size - 2):
            f = s.conv_body_down[i](f)
            skips.insert(0, f)
        f = F.leaky_relu(s.final_conv(f), 0.2)
        latent = s.final_linear(f.reshape(1, -1)).view(1, -1, s.nsf)
        for i in range(s.log_size - 2):
            f = s.conv_body_up[i](f + skips[i])
            conds.append(s.condition_scale[i](f))
            conds.append(s.condition_shift[i](f))
        return s.stylegan_decoder(latent, conds)


def load(m, path):
    d = torch.load(path, map_location='cpu', weights_only=True)
    sd = d.get('params_ema', d.get('params', d))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    # the style MLP (unused) and toRGB's intermediate outputs may differ only
    bad = [k for k in missing if not k.startswith('stylegan_decoder.style_mlp')]
    if bad or unexpected:
        sys.exit(f'weights do not match: missing {bad[:5]} unexpected {unexpected[:5]}')
    return m.eval()


def main():
    kind, pth, out = sys.argv[1:4]
    if kind == 'esrgan':
        t = int(sys.argv[4]) if len(sys.argv) > 4 else 128
        m, x = load(RRDBNet(), pth), torch.rand(1, 3, t, t)
    else:
        m, x = load(GFPGAN(), pth), torch.rand(1, 3, 512, 512) * 2 - 1
    with torch.no_grad():
        torch.onnx.export(m, x, out, input_names=['input'], output_names=['output'],
                          opset_version=17, dynamo=False)
    print('wrote', out)


if __name__ == '__main__':
    main()
