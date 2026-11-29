#!/usr/bin/env python3
"""
export_anysplat.py - export AnySplat's network to ONNX (for MNNConvert)

    export_anysplat.py <AnySplat-src> <model.safetensors> out [views] [size]
    export_anysplat.py <AnySplat-src> <model.safetensors> --check [views] [size]

AnySplat (MIT, InternRobotics/AnySplat; weights lhjiang/anysplat on Hugging
Face): unposed photos -> camera poses, depth and 3-D Gaussians in one pass.
The network is VGGT-1B's aggregator, camera head and depth head plus
AnySplat's DPT Gaussian head. Only the network is exported:

    input   images      [V, 3, S, S]  RGB in 0..1, S a multiple of 14 (448)
    outputs pose        [V, 9]        VGGT's absT_quaR_FoV (last iteration)
            depth       [V, S, S]     depth along the camera's z
            depth_conf  [V, S, S]
            gs          [V, 84, S, S] raw Gaussian parameters: density, 3
                                      scales, 4 rotation, 75 SH (3 x 25),
                                      then the voxel-fusion confidence

The rest of AnySplat's forward -- poses to matrices, depth to points, the
voxel fusion (torch_scatter, a data-dependent count) and the Gaussian
adapter (softplus scales, normalised quaternions, the SH mask) -- is a few
loops and is done in C (core/pzsplat.c).

The AnySplat source tree is imported module by module (its package
__init__ files pull in training code: lightning, gsplat, pytorch3d...), so
only torch and einops are needed. The checkpoint is read with safetensors
(tensors only).
"""
import sys, types, importlib.util, os
import torch
import torch.nn as nn


def stub_packages(root):
    """make src, src.model, src.model.encoder ... importable without running
    their __init__.py"""
    for name in ["src", "src.model", "src.model.encoder", "src.model.encoder.heads",
                 "src.model.encoder.vggt", "src.model.encoder.vggt.heads",
                 "src.model.encoder.vggt.models", "src.model.encoder.vggt.utils"]:
        m = types.ModuleType(name)
        m.__path__ = [os.path.join(root, *name.split("."))]
        sys.modules[name] = m
    # head_modules imports xformers (for a module the Gaussian head does not use)
    xf = types.ModuleType("xformers")
    xf.ops = types.ModuleType("xformers.ops")
    sys.modules["xformers"] = xf
    sys.modules["xformers.ops"] = xf.ops


class AnySplatNet(nn.Module):
    def __init__(s):
        super().__init__()
        from src.model.encoder.vggt.models.aggregator import Aggregator
        from src.model.encoder.vggt.heads.camera_head import CameraHead
        from src.model.encoder.vggt.heads.dpt_head import DPTHead
        from src.model.encoder.heads.vggt_dpt_gs_head import VGGT_DPT_GS_Head
        s.aggregator = Aggregator(img_size=518, patch_size=14, embed_dim=1024)
        s.aggregator.use_checkpoint = False
        s.camera_head = CameraHead(dim_in=2048)
        s.depth_head = DPTHead(dim_in=2048, output_dim=2, activation="exp", conf_activation="expp1")
        s.gaussian_param_head = VGGT_DPT_GS_Head(dim_in=2048, patch_size=(14, 14), output_dim=84,
                                                 activation="norm_exp", conf_activation="expp1",
                                                 features=256)

    def forward(s, images):
        img = images.unsqueeze(0)                      # [1, V, 3, S, S]
        h, w = img.shape[-2:]
        tokens, psi = s.aggregator(img, intermediate_layer_idx=[4, 11, 17, 23])
        pose = s.camera_head(tokens)[-1]
        depth, conf = s.depth_head(tokens, images=img, patch_start_idx=psi)
        gs = s.gaussian_param_head(tokens, None, img, patch_start_idx=psi, image_size=(h, w))
        return pose[0], depth[0, ..., 0], conf[0], gs[0]


def grouped_attention(G):
    """VGGT's attention with the heads taken G at a time: the score matrix of
    the global attention (all views' tokens against all) is the largest
    tensor in the network, [heads, V*P, V*P]; in groups the converted graph
    holds only G heads' worth at once"""
    from src.model.encoder.vggt.layers.attention import Attention

    def forward(self, x, pos=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)
        outs = []
        for g in range(0, self.num_heads, G):
            a = (q[:, g:g + G] * self.scale) @ k[:, g:g + G].transpose(-2, -1)
            outs.append(a.softmax(dim=-1) @ v[:, g:g + G])
        x = torch.cat(outs, 1) if len(outs) > 1 else outs[0]
        return self.proj(x.transpose(1, 2).reshape(B, N, C))

    Attention.forward = forward


def load(root, ckpt):
    stub_packages(root)
    grouped_attention(int(os.environ.get("PZ_ATTN_GROUP", "2")))
    from safetensors.torch import load_file
    net = AnySplatNet()
    sd = {k[len("encoder."):]: v.float() for k, v in load_file(ckpt).items() if k.startswith("encoder.")}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    # VGGT's buffers (_resnet_mean/std) and RoPE caches are not in the file
    missing = [k for k in missing if "_resnet" not in k]
    if missing or unexpected:
        sys.exit("weights do not match: missing %s unexpected %s" % (missing[:8], unexpected[:8]))
    return net.eval()


class Backbone(nn.Module):
    """all views together: the aggregator and the camera head"""

    def __init__(s, net):
        super().__init__()
        s.aggregator, s.camera_head = net.aggregator, net.camera_head

    def forward(s, images):
        tokens, _ = s.aggregator(images.unsqueeze(0), intermediate_layer_idx=[4, 11, 17, 23])
        # one output, [V, 4, P, 2048]: with the four layers as separate graph
        # outputs MNN's converted graph computes them wrong
        return s.camera_head(tokens)[-1][0], torch.stack([t[0] for t in tokens], 1)


class Heads(nn.Module):
    """one view at a time: the depth head and the Gaussian head"""

    def __init__(s, net):
        super().__init__()
        s.depth_head, s.gaussian_param_head = net.depth_head, net.gaussian_param_head

    def forward(s, image, tok):
        img = image[None, None]                      # [1, 1, 3, S, S]
        h, w = img.shape[-2:]
        tokens = [tok[None, None, i] for i in range(4)]  # [1, 1, P, 2048]
        depth, conf = s.depth_head(tokens, images=img, patch_start_idx=5)
        gs = s.gaussian_param_head(tokens, None, img, patch_start_idx=5, image_size=(h, w))
        return depth[0, ..., 0], conf[0], gs[0]


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    root, ckpt, out = sys.argv[1:4]
    V = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    S = int(sys.argv[5]) if len(sys.argv) > 5 else 448
    torch.set_grad_enabled(False)
    net = load(root, ckpt)
    torch.manual_seed(0)
    x = torch.rand(V, 3, S, S)
    # DINOv2 resamples its position embedding to the patch grid with an
    # antialiased bicubic (no ONNX op); the size is fixed, so store the result
    pe = net.aggregator.patch_embed
    fixed = pe.interpolate_pos_encoding(torch.zeros(1, (S // 14) ** 2 + 1, 1024), S, S).detach()
    pe.interpolate_pos_encoding = lambda x, w, h: fixed.to(x.dtype)
    # the patch grid's positions for RoPE (cartesian_prod: no ONNX op either),
    # one copy per view
    pos = net.aggregator.position_getter(1, S // 14, S // 14, device="cpu").clone()
    net.aggregator.position_getter = lambda b, hh, ww, device: pos.expand(b, -1, -1)
    if out == "--check":
        p, d, c, g = net(x)
        print("pose", p.shape, p[0].tolist())
        print("depth", d.shape, d.min().item(), d.max().item(), "conf", c.mean().item())
        print("gs", g.shape, g.abs().mean().item())
        return
    torch.onnx.export(Backbone(net), (x,), out + "_backbone.onnx", input_names=["images"],
                      output_names=["pose", "tokens"],
                      dynamic_axes={k: {0: "views"} for k in ["images", "pose", "tokens"]},
                      opset_version=17, dynamo=False, external_data=True)
    t = Backbone(net)(x)[1]
    torch.onnx.export(Heads(net), (x[0], t[0]), out + "_heads.onnx",
                      input_names=["image", "tokens"], output_names=["depth", "depth_conf", "gs"],
                      opset_version=17, dynamo=False, external_data=True)
    print("wrote", out + "_backbone.onnx", out + "_heads.onnx")


if __name__ == "__main__":
    main()
