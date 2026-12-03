"""export_s1.py <run dir> <out dir>: TRELLIS-image-large stage 1 to ONNX (fp32), with reference data.

  dino.onnx     img [1,3,518,518] (RGB 0..1, background premultiplied to black)
                -> tok [1,1374,1024]: DINOv2 ViT-L/14-reg x_prenorm, layer-normed (no affine),
                   ImageNet normalisation inside the graph
  flow.onnx     x [1,8,16,16,16], t [1] (1000 * flow time), cond [1,1374,1024] -> v [1,8,16,16,16]
                (its linear layers SparseConv3D nodes without a table: row-major on MNN)
  enc.onnx      occ [1,1,64,64,64] (0/1) -> z [1,8,16,16,16] (posterior mean)
  dec.onnx      z [1,8,16,16,16] -> logits [1,1,64,64,64]
Reference data (raw float32, C order) in <out>/ref/: dino_in/out (view 0), flow_x/t/cond/out,
enc_in/out, dec_in/out, plus tok_all (all views) for the end-to-end check.
Runs on CPU for the export; the references come from the same fp32 models."""
import os, sys, glob, json, time
os.environ['ATTN_BACKEND'] = 'naive'; os.environ['XFORMERS_DISABLED'] = '1'; os.environ.setdefault('SPCONV_ALGO', 'native')
sys.path.insert(0, '/space/bixi/1/users/fangq/tmp/pizzicato/trellis/src'); sys.path.insert(0, '/drives/hoyi1/users/fangq/tmp/trellis/stubs')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from trellis import models
import math
import trellis.modules.attention.full_attn as _fa
def _fused_sdpa(q, k, v):
    # softmax(q k^T * scale + 0) v in the form MNNConvert --transformerFuse turns into one
    # Attention op (MNN's flash attention on OpenCL: no score tensor at all); the zero mask
    # is there because the pattern needs its Add
    N, L, H, C = q.shape
    a = q.permute(0, 2, 1, 3) @ k.permute(0, 2, 3, 1) * (1 / math.sqrt(C)) + torch.zeros(1, 1, 1, k.shape[1])
    o = torch.softmax(a, -1) @ v.permute(0, 2, 1, 3)
    return o.permute(0, 2, 1, 3).reshape(N, L, H * C).unflatten(-1, (H, C))
_fa._naive_sdpa = _fused_sdpa
from trellis.modules.attention.modules import MultiHeadRMSNorm as _MHRMS
def _rms_forward(self, x):
    # normalize(x) * gamma * scale as the RMS norm MNNConvert fuses (x * rsqrt(mean(x^2) + eps):
    # one LayerNorm op, not eight), its weight gamma * scale / sqrt(D)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-12) * (self.gamma * (self.scale / math.sqrt(x.shape[-1])))
_MHRMS.forward = _rms_forward
class _PowGelu(nn.Module):
    # tanh GELU as MNNConvert's FuseGeLu matches it (one GELU op, not nine)
    def forward(s, h):
        return h * ((torch.tanh((h + torch.pow(h, 3.0) * 0.044715) * 0.7978845608028654) + 1.0) * 0.5)
def _pow_gelu(m):
    for mod in list(m.modules()):
        for name, ch in list(mod.named_children()):
            if isinstance(ch, nn.GELU) and ch.approximate == 'tanh':
                setattr(mod, name, _PowGelu())
    return m

class _SpLin(torch.autograd.Function):
    # x @ w[0] + b, w [1, Ci, Co]: a SparseConv3D node without a table (MNN's tensor-core GEMM
    # on row-major rows: no conversions to and from NC4HW4 around a 1x1 Convolution)
    @staticmethod
    def forward(ctx, x, w, b):
        return x @ w[0] + b
    @staticmethod
    def symbolic(g, x, w, b):
        # the output's type, so shapes after it stay known (a size from it is a constant)
        y = g.op("pz::SparseConv3D", x, w, b)
        xs, ws = x.type().sizes(), w.type().sizes()
        if xs is not None and ws is not None:
            y.setType(x.type().with_sizes(list(xs[:-1]) + [ws[-1]]))
        return y
def _rowmajor_linears(m):
    # the flow's linear layers (channels multiples of 32: the tensor-core kernel's tiles)
    for lin in m.modules():
        if isinstance(lin, nn.Linear) and lin.in_features % 32 == 0 and lin.out_features % 32 == 0 and lin.bias is not None:
            lin.forward = (lambda l: lambda x: _SpLin.apply(x, l.weight.t()[None], l.bias))(lin)
    return m

run, out = sys.argv[1], sys.argv[2]
os.makedirs(out + '/ref', exist_ok=True)
snap = glob.glob('/drives/hoyi1/users/fangq/tmp/trellis/hf/hub/models--microsoft--TRELLIS-image-large/snapshots/*')[0]
torch.set_grad_enabled(False)
dev = 'cpu'
def save(name, a): np.ascontiguousarray(a.detach().float().cpu().numpy() if torch.is_tensor(a) else a, dtype=np.float32).tofile(out + '/ref/' + name + '.bin')
def export(m, args, names, outs, path):
    t0 = time.time()
    torch.onnx.export(m, args, path, input_names=names, output_names=outs, opset_version=17, do_constant_folding=True,
                      custom_opsets={'pz': 1})
    print('exported %s in %.0f s' % (path, time.time() - t0)); sys.stdout.flush()

only = os.environ.get('ONLY', 'dino,flow,enc,dec').split(',')

# --- DINOv2 ---
class Dino(nn.Module):
    def __init__(s, m):
        super().__init__(); s.m = m
        s.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        s.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(s, img):
        f = s.m.forward_features((img - s.mean) / s.std)['x_prenorm']
        return F.layer_norm(f, f.shape[-1:])
views = sorted(glob.glob(run + '/cond*.png'))
imgs = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert('RGB').resize((518, 518), Image.LANCZOS), np.float32) / 255).permute(2, 0, 1) for p in views])
dino = Dino(torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14_reg', pretrained=True).eval()).eval()
tok = torch.cat([dino(imgs[i:i + 1]) for i in range(len(imgs))])
save('tok_all', tok); save('dino_in', imgs[:1]); save('dino_out', tok[:1])
print('DINOv2: %d views -> %s' % (len(imgs), list(tok.shape))); sys.stdout.flush()
if 'dino' in only: export(dino, (imgs[:1],), ['img'], ['tok'], out + '/dino.onnx')
del dino

# --- the coarse VAE ---
enc = models.from_pretrained(snap + '/ckpts/ss_enc_conv3d_16l8_fp16').eval(); enc.convert_to_fp32(); enc.float()
dec = models.from_pretrained(snap + '/ckpts/ss_dec_conv3d_16l8_fp16').eval(); dec.convert_to_fp32(); dec.float()
occ = torch.from_numpy(np.load(run + '/occ64.npy')).float()[None, None]
z0 = enc(occ); lg = dec(z0)
save('enc_in', occ); save('enc_out', z0); save('dec_in', z0); save('dec_out', lg)
print('VAE: occupancy %d -> z %s -> logits, IoU %.3f' % (occ.sum().item(), list(z0.shape),
      ((lg > 0) & (occ > 0)).sum().item() / ((lg > 0) | (occ > 0)).sum().item())); sys.stdout.flush()
class Enc(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, occ): return s.m(occ, sample_posterior=False)
if 'enc' in only: export(Enc(enc), (occ,), ['occ'], ['z'], out + '/enc.onnx')
if 'dec' in only: export(dec, (z0,), ['z'], ['logits'], out + '/dec.onnx')

# --- the flow transformer ---
flow = models.from_pretrained(snap + '/ckpts/ss_flow_img_dit_L_16l8_fp16').eval(); flow.convert_to_fp32(); flow.float(); flow.dtype = torch.float32
flow = _rowmajor_linears(_pow_gelu(flow))
g = torch.Generator().manual_seed(3)
x = torch.randn(1, 8, 16, 16, 16, generator=g); t = torch.tensor([800.0])
v = flow(x, t, tok[:1])
save('flow_x', x); save('flow_t', t); save('flow_cond', tok[:1]); save('flow_out', v)
print('flow: v %s, |v| %.3f' % (list(v.shape), v.norm().item())); sys.stdout.flush()
if 'flow' in only:
    os.makedirs(out + '/flow_onnx', exist_ok=True); export(flow, (x, t, tok[:1]), ['x', 't', 'cond'], ['v'], out + '/flow_onnx/flow.onnx')
json.dump({'views': views, 'tok_shape': list(tok.shape)}, open(out + '/ref/info.json', 'w'), indent=1)
print('done')
