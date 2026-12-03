"""export_s2dec.py <mnn dir>: TRELLIS stage 2's mesh decoder (SLatMeshDecoder, up to its output
layer: the FlexiCubes features of each 256^3 voxel) in a gather form for MNN.

  inputs   slat [Np, 8] (the structured latent), pos64 [Np, 3], wid0 / wid1 [Np] (the 8^3 window
           of each voxel, unshifted / shifted by 4: swin attention within a window), kmask
           [1, 1, 1, Np] (0 real, -1e9 padding), real [N] (int32: the real rows), nbr128 [27, 8N],
           nbr256 [27, 64N] (int32; 8N / 64N = absent)
  output   f [64Np, 8]: the 8 corner signed distances of each 256^3 voxel (of the output
           layer's 101 channels -- sdf 8, deform 24, weights 21, colour 48 -- the only ones
           Pizzicato uses)
The submanifold convolutions are SparseConv3D nodes (MNN's gather GEMM: no 27 gathers);
the first of each subdivision reads the parents' rows through the children's neighbours'
parents (nbr // 8) instead of copying every parent to its 8 children. The swin attention
is one fused Attention a block with the window mask built once a shift.
Row i*8+j of a level is child j (x, y, z bits) of row i of the level below, as TRELLIS's
SparseSubdivide. Checks against TRELLIS (spconv convolutions on shuffled rows: see export_s2.py),
exports mnn/dec_onnx/sdec.onnx with dynamic N, Np."""
import os, sys, glob, math, time
os.environ['ATTN_BACKEND'] = 'naive'; os.environ['SPARSE_ATTN_BACKEND'] = 'xformers'; os.environ.setdefault('SPCONV_ALGO', 'native')
sys.path.insert(0, '/space/bixi/1/users/fangq/tmp/pizzicato/trellis/src'); sys.path.insert(0, '/drives/hoyi1/users/fangq/tmp/trellis/stubs')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from trellis import models
from trellis.modules import sparse as sp
import spconv.pytorch as _spc
from trellis.modules.sparse.conv import conv_spconv as _cs

md = sys.argv[1]; R = md + '/ref/'
torch.set_grad_enabled(False)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
snap = glob.glob('/drives/hoyi1/users/fangq/tmp/trellis/hf/hub/models--microsoft--TRELLIS-image-large/snapshots/*')[0]

_orig_fwd = _cs.SparseConv3d.forward
def _shuffled_fwd(self, x):
    if not isinstance(self.conv, _spc.SubMConv3d):
        return _orig_fwd(self, x)
    d = x.data; n = d.features.shape[0]
    perm = torch.randperm(n, device=d.features.device, generator=torch.Generator(device=d.features.device).manual_seed(n))
    inv = torch.argsort(perm)
    t = _spc.SparseConvTensor(d.features[perm], d.indices[perm], d.spatial_shape, d.batch_size)
    return x.replace(self.conv(t).features[inv])
_cs.SparseConv3d.forward = _shuffled_fwd

OFF = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
CH = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])   # torch.nonzero(ones(2,2,2)) order
def pad8(n): return (n + 7) // 8 * 8
def pad32(n): return (n + 31) // 32 * 32
def nbrs(c, R_, absent):
    key = lambda q: (q[:, 0].astype(np.int64) * R_ + q[:, 1]) * R_ + q[:, 2]
    k0 = key(c); o = np.argsort(k0); ks = k0[o]
    nb = np.full((27, len(c)), absent, np.int32)
    for k, d in enumerate(OFF):
        q = c + d; ok = np.all((q >= 0) & (q < R_), 1)
        kq = key(np.clip(q, 0, R_ - 1)); p = np.minimum(np.searchsorted(ks, kq), len(c) - 1)
        hit = ok & (ks[p] == kq); nb[k, hit] = o[p[hit]]
    return nb
def subdiv(c): return (c[:, None, :] * 2 + CH[None]).reshape(-1, 3)
def wid(c, shift):
    s = (c + shift) // 8
    return ((s[:, 0] * 9 + s[:, 1]) * 9 + s[:, 2]).astype(np.float32)

class _SpConv(torch.autograd.Function):
    """out[..., m, :] = b + sum_k x[..., nbr[k, m], :] @ w[k], a neighbour out of [0, Nin)
    absent: exported as one SparseConv3D node (MNN's tensor-core gather GEMM)"""
    @staticmethod
    def forward(ctx, x, nbr, w, b):
        nin = x.shape[-2]
        idx = torch.where((nbr >= 0) & (nbr < nin), nbr, torch.full_like(nbr, nin)).long()
        xz = torch.cat([x, torch.zeros_like(x[..., :1, :])], -2)
        out = b + xz[..., idx[0], :] @ w[0]
        for k in range(1, w.shape[0]):
            out = out + xz[..., idx[k], :] @ w[k]
        return out
    @staticmethod
    def symbolic(g, x, nbr, w, b):
        return g.op("pz::SparseConv3D", x, nbr, w, b)

class GDec(nn.Module):
    def __init__(s, m):
        super().__init__(); s.m = m
        def wk(conv):
            w = conv.conv.weight
            return torch.stack([w[:, k // 9, k // 3 % 3, k % 3, :].t() for k in range(27)]).contiguous()
        s.W = nn.ParameterList(); s.B = nn.ParameterList(); s.SW = nn.ParameterList(); s.SB = nn.ParameterList()
        for blk in m.upsample:
            for cv in (blk.out_layers[0], blk.out_layers[3]):
                s.W.append(nn.Parameter(wk(cv), requires_grad=False)); s.B.append(nn.Parameter(cv.conv.bias.detach().clone(), requires_grad=False))
            sk = blk.skip_connection.conv
            # spconv's 1x1 SubMConv3d reads its (Cout, 1, 1, 1, Cin) weight's memory as [Cin, Cout] (dbg_dec.py)
            co, ci = sk.weight.shape[0], sk.weight.shape[-1]
            s.SW.append(nn.Parameter(sk.weight.detach().reshape(ci, co).t().contiguous(), requires_grad=False))
            s.SB.append(nn.Parameter(sk.bias.detach().clone(), requires_grad=False))
    def conv(s, i, h, nbr):
        return _SpConv.apply(h, nbr, s.W[i], s.B[i])
    @staticmethod
    def gn(norm, h):   # over all voxels, as SparseGroupNorm
        return F.group_norm(h.t()[None], norm.num_groups, norm.weight, norm.bias, norm.eps)[0].t()
    @staticmethod
    def gnm(norm, h, ms):
        """the same over the real rows only; ms [R, 1]: 1 / (real rows x channels a group) on the
        real rows, 0 on the padding -- so every row count stays a multiple of 8 (MNN's OpenCL gets
        the last rows of others wrong) and no scalar is divided by (MNN's OpenCL gives 0 there);
        the sums over rows as reductions of the masked rows (a [1, R] x [R, C] product is
        a slow GEMV in MNN)"""
        G = norm.num_groups; C = norm.num_channels; k = C // G
        mean = (h * ms).sum(0).reshape(G, k).sum(1)                     # [G]
        d = h - mean[:, None].expand(G, k).reshape(1, C)
        var = (d * d * ms).sum(0).reshape(G, k).sum(1)
        inv = torch.rsqrt(var + norm.eps)[:, None].expand(G, k).reshape(1, C)
        return d * inv * norm.weight + norm.bias
    @staticmethod
    def rms(norm, x):
        return F.normalize(x, dim=-1) * norm.gamma * norm.scale
    @staticmethod
    def gelu(h):   # tanh GELU as MNNConvert's FuseGeLu matches it (one GELU op, not nine)
        return h * ((torch.tanh((h + torch.pow(h, 3.0) * 0.044715) * 0.7978845608028654) + 1.0) * 0.5)
    def block(s, b, x, mask):
        H = b.attn.num_heads
        h = b.norm1(x)
        qkv = F.linear(h, b.attn.to_qkv.weight, b.attn.to_qkv.bias)
        qkv = qkv.reshape(qkv.shape[0], qkv.shape[1], 3, H, -1)
        q, k, v = qkv.unbind(2)
        if b.attn.qk_rms_norm: q, k = s.rms(b.attn.q_rms_norm, q), s.rms(b.attn.k_rms_norm, k)
        # softmax(q k^T * scale + mask) v in the form MNNConvert --transformerFuse turns into
        # one Attention op (MNN's flash attention on OpenCL); mask [1, 1, Np, Np]: the windows
        sc = 1 / math.sqrt(q.shape[-1])
        a = q.permute(0, 2, 1, 3) @ k.permute(0, 2, 3, 1) * sc + mask
        o = (torch.softmax(a, -1) @ v.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        o = o.reshape(o.shape[0], o.shape[1], -1)
        x = x + F.linear(o, b.attn.to_out.weight, b.attn.to_out.bias)
        h = b.norm2(x)
        fc1, fc2 = b.mlp.mlp[0], b.mlp.mlp[2]
        return x + F.linear(s.gelu(F.linear(h, fc1.weight, fc1.bias)), fc2.weight, fc2.bias)
    def forward(s, slat, pos64, wid0, wid1, kmask, rm64, rm128, rm256, nbr128, nbr256):
        m = s.m
        h = F.linear(slat, m.input_layer.weight, m.input_layer.bias) + m.pos_embedder(pos64)
        h = h[None]
        # the windows: a query sees the keys of its window (the padding: no one's)
        masks = [torch.where(w[:, None] == w[None, :], 0.0, -1e9)[None, None] + kmask for w in (wid0, wid1)]
        for i, b in enumerate(m.blocks):
            h = s.block(b, h, masks[i % 2])
        h = h[0]
        for j, (blk, nbr, mi, mo) in enumerate(zip(m.upsample, (nbr128, nbr256), (rm64, rm128), (rm128, rm256))):
            # child i*8+j is a copy of parent i: its neighbours' rows are their parents'
            a = F.silu(s.gnm(blk.act_layers[0], h, mi))
            a = s.conv(2 * j, a, torch.div(nbr, 8, rounding_mode='floor'))
            a = F.silu(s.gnm(blk.out_layers[1], a, mo))
            a = s.conv(2 * j + 1, a, nbr)
            sk = F.linear(h, s.SW[j], s.SB[j])
            h = a + sk[:, None].expand(-1, 8, -1).reshape(-1, sk.shape[1])
        return F.linear(h, m.out_layer.weight[:8], m.out_layer.bias[:8])

dec = models.from_pretrained(snap + '/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16').eval()
dec.convert_to_fp32(); dec.float(); dec.dtype = torch.float32; dec = dec.to(dev)
print('blocks %d, window %d, attn %s, upsample %d, out %d channels' % (len(dec.blocks), dec.window_size, dec.attn_mode, len(dec.upsample), dec.out_layer.out_features))
occ = np.load(R + 's1_occ_0.5.npy'); c64 = np.argwhere(occ).astype(np.int32)
N = len(c64); Np = pad32(N)
c128 = subdiv(c64); c256 = subdiv(c128)
g = np.random.default_rng(9)
slat = np.zeros((Np, 8), np.float32); slat[:N] = g.standard_normal((N, 8)) * 2
pos64 = np.zeros((Np, 3), np.float32); pos64[:N] = c64
w0 = np.full(Np, -1, np.float32); w0[:N] = wid(c64, 0)
w1 = np.full(Np, -1, np.float32); w1[:N] = wid(c64, 4)
kmask = np.zeros((1, 1, 1, Np), np.float32); kmask[..., N:] = -1e9
# the scaled masks (every group norm at a level has the same channels a group: 768/32 at 64^3,
# 192/32 at 128^3 (both), 96/32 at 256^3)
k64, k128, k256 = dec.upsample[0].act_layers[0].num_channels // 32, dec.upsample[0].out_layers[1].num_channels // 32, dec.upsample[1].out_layers[1].num_channels // 32
assert dec.upsample[1].act_layers[0].num_channels // 32 == k128
rm64 = np.zeros((Np, 1), np.float32); rm64[:N] = 1.0 / (N * k64)
rm128 = np.zeros((8 * Np, 1), np.float32); rm128[:8 * N] = 1.0 / (8 * N * k128)
rm256 = np.zeros((64 * Np, 1), np.float32); rm256[:64 * N] = 1.0 / (64 * N * k256)
print('channels a group: %d %d %d' % (k64, k128, k256))
# all Np rows subdivided; the padding's children have no neighbours and are no one's
c64p = np.r_[c64, np.zeros((Np - N, 3), np.int32)]
c128p = subdiv(c64p); c256p = subdiv(c128p)
def nbrs_pad(cp, nreal_rows, R_):
    nb = np.full((27, len(cp)), len(cp), np.int32)
    sub = nbrs(cp[:nreal_rows], R_, nreal_rows)
    sub[sub == nreal_rows] = len(cp)
    nb[:, :nreal_rows] = sub
    return nb
n128 = nbrs_pad(c128p, 8 * N, 128); n256 = nbrs_pad(c256p, 64 * N, 256)
T = lambda a: torch.from_numpy(a).to(dev)
# TRELLIS: the decoder up to its output layer
st = sp.SparseTensor(feats=T(slat[:N]), coords=torch.from_numpy(np.c_[np.zeros(N, np.int32), c64]).int().to(dev))
h = sp.SparseTensor.__new__(sp.SparseTensor)
from trellis.models.structured_latent_vae.base import SparseTransformerBase
h = SparseTransformerBase.forward(dec, st)
for blk in dec.upsample:
    h = blk(h)
fr = dec.out_layer(h)
assert np.array_equal(fr.coords[:, 1:].cpu().numpy(), c256), 'subdivision order differs'
fr = fr.feats.float().cpu().numpy()
gm = GDec(dec).to(dev).eval()
args = [T(slat), T(pos64), T(w0), T(w1), T(kmask), T(rm64), T(rm128), T(rm256), T(n128), T(n256)]
fg = gm(*args).cpu().numpy()[:64 * N]
rel = np.linalg.norm(fg - fr[:, :8]) / np.linalg.norm(fr[:, :8])
print('gather form vs TRELLIS (sdf): rel err %.2e, max %.2e' % (rel, np.abs(fg - fr[:, :8]).max()))
for k, a in [('slat', slat), ('pos64', pos64), ('wid0', w0), ('wid1', w1), ('kmask', kmask), ('rm64', rm64), ('rm128', rm128), ('rm256', rm256), ('nbr128', n128), ('nbr256', n256), ('f', np.ascontiguousarray(fr[:, :8]))]:
    np.ascontiguousarray(a).tofile(R + 'd2_%s.bin' % k)
open(R + 'd2_dims.txt', 'w').write('%d %d\n' % (N, Np))
if os.environ.get('EXPORT', '1') == '1' and rel < 1e-3:
    gm = gm.cpu()
    a2 = [a.cpu() for a in args]
    class Wrap(nn.Module):
        def __init__(s, g): super().__init__(); s.g = g
        def forward(s, *a):
            return s.g(*a)
    os.makedirs(md + '/dec_onnx', exist_ok=True)
    names = ['slat', 'pos64', 'wid0', 'wid1', 'kmask', 'rm64', 'rm128', 'rm256', 'nbr128', 'nbr256']
    dyn = {'slat': {0: 'Np'}, 'pos64': {0: 'Np'}, 'wid0': {0: 'Np'}, 'wid1': {0: 'Np'}, 'kmask': {3: 'Np'}, 'rm64': {0: 'Np'},
           'rm128': {0: 'Np8'}, 'rm256': {0: 'Np64'},
           'nbr128': {1: 'Np8'}, 'nbr256': {1: 'Np64'}, 'f': {0: 'Np64'}}
    t0 = time.time()
    torch.onnx.export(Wrap(gm).eval(), tuple(a2), md + '/dec_onnx/sdec.onnx', input_names=names, output_names=['f'],
                      dynamic_axes=dyn, opset_version=17, do_constant_folding=True, custom_opsets={'pz': 1})
    print('exported in %.0f s' % (time.time() - t0))
print('done')
