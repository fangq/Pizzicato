"""export_s2b.py <mnn dir> [t0 tag]: export_s2.py with the views batched: cond [B, 1374, 1024]
(B: the views, and the all-zero unconditional one), v [B, Np, 8]; the input blocks (the same for
every view: one latent, one time) run once, the transformer and output blocks per batch row.

(from export_s2.py) TRELLIS stage 2's flow model (SLatFlowModel) in a gather form
MNN can run: each submanifold 3x3x3 sparse convolution is sum_k Gather(x, nbr[k]) @ W_k, the 2x
mean pooling a sum of 8 Gathers over a count, the upsampling one Gather, self-attention dense
over the (padded) tokens with a key mask. Index tables come in as inputs (pz builds them in C).

  inputs   x [Np, 8], nbr64 [27, Np] (int32; Np = absent), down [8, Mp] (int32; Np = none),
           cnt [Mp, 1], up [Np] (int32), nbr32 [27, Mp] (int32; Mp = absent), pos32 [Mp, 3],
           kmask [1, 1, 1, Mp] (0 real, -1e9 padding), t [1], cond [1, 1374, 1024]
  output   v [Np, 8]
N voxels of the 64^3 structure, M their 32^3 parents; Np, Mp: padded to multiples of 8.
Checks the gather form against TRELLIS's spconv model on the stage-1 reference occupancy, then
exports mnn/slat_onnx/slat.onnx with dynamic Np, Mp; reference data in mnn/ref/s2_*."""
import os, sys, glob, math, time
os.environ['ATTN_BACKEND'] = 'naive'; os.environ['SPARSE_ATTN_BACKEND'] = 'xformers'; os.environ.setdefault('SPCONV_ALGO', 'native')
sys.path.insert(0, '/space/bixi/1/users/fangq/tmp/pizzicato/trellis/src'); sys.path.insert(0, '/drives/hoyi1/users/fangq/tmp/trellis/stubs')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from trellis import models
from trellis.modules import sparse as sp

md = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else '0.5'
R = md + '/ref/'
torch.set_grad_enabled(False)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
snap = glob.glob('/drives/hoyi1/users/fangq/tmp/trellis/hf/hub/models--microsoft--TRELLIS-image-large/snapshots/*')[0]
OFF = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])   # k = 9(a+1) + 3(b+1) + (c+1)

def pad8(n): return (n + 7) // 8 * 8
def pad32(n): return (n + 31) // 32 * 32

def tables(c64):
    """the index tables for N coordinates at 64^3 (C order, any order of rows)"""
    N = len(c64); Np = pad32(N)
    def nbrs(c, R_, n_pad, absent):
        key = lambda q: (q[:, 0].astype(np.int64) * R_ + q[:, 1]) * R_ + q[:, 2]
        k0 = key(c); o = np.argsort(k0); ks = k0[o]
        nb = np.full((27, n_pad), absent, np.int32)
        for k, d in enumerate(OFF):
            q = c + d; ok = np.all((q >= 0) & (q < R_), 1)
            kq = key(np.clip(q, 0, R_ - 1)); p = np.minimum(np.searchsorted(ks, kq), len(c) - 1)
            hit = ok & (ks[p] == kq); nb[k, :len(c)][hit] = o[p[hit]]
        return nb
    nbr64 = nbrs(c64, 64, Np, Np)
    par = c64 // 2
    pk = (par[:, 0] * 32 + par[:, 1]) * 32 + par[:, 2]
    upk, inv = np.unique(pk, return_inverse=True)
    M = len(upk); Mp = pad8(M)
    c32 = np.stack([upk // 1024, upk // 32 % 32, upk % 32], 1).astype(np.int32)
    down = np.full((8, Mp), Np, np.int32); cnt = np.ones((Mp, 1), np.float32); fill = np.zeros(Mp, np.int64)
    for i, p in enumerate(inv):
        down[fill[p], p] = i; fill[p] += 1
    cnt[:M, 0] = fill[:M] + 1   # TRELLIS's scatter_reduce('mean') counts its zero start too (include_self)
    up = np.zeros(Np, np.int32); up[:N] = inv
    nbr32 = nbrs(c32, 32, Mp, Mp)
    pos32 = np.zeros((Mp, 3), np.float32); pos32[:M] = c32
    kmask = np.zeros((1, 1, 1, Mp), np.float32); kmask[..., M:] = -1e9
    return dict(nbr64=nbr64, down=down, cnt=cnt, up=up, nbr32=nbr32, pos32=pos32, kmask=kmask), N, Np, M, Mp, c32

class GFlow(nn.Module):
    def __init__(s, m):
        super().__init__(); s.m = m
        def wk(conv):   # spconv SubMConv3d weight (Cout, kz, ky, kx, Cin) -> [27, Cin, Cout]
            w = conv.conv.weight
            return torch.stack([w[:, k // 9, k // 3 % 3, k % 3, :].t() for k in range(27)]).contiguous()
        s.W = nn.ParameterList(); s.B = nn.ParameterList()
        for blk in list(m.input_blocks) + list(m.out_blocks):
            for cv in (blk.conv1, blk.conv2):
                s.W.append(nn.Parameter(wk(cv), requires_grad=False)); s.B.append(nn.Parameter(cv.conv.bias.detach().clone(), requires_grad=False))
    @staticmethod
    def flat(nbr):   # nbr [27, R] -> (each row's 27 neighbours in a row [R * 27], the same * 27 + k)
        nt = nbr.t()
        return nt.reshape(-1), (nt * 27 + torch.arange(27, dtype=nt.dtype, device=nt.device)).reshape(-1)
    def conv(s, i, h, tb, zero_first=False):   # h [R, C] or [B, R, C]: the rows the next-to-last axis;
        nf, nk = tb                               # tb = flat(nbr), whose absent index is R (or 0: zero_first)
        c = h[..., :1, :]
        # the absent neighbour's zero row (c - c: no traced constant)
        hz = torch.cat([c - c, h], -2) if zero_first else torch.cat([h, c - c], -2)
        ci, co = s.W[i].shape[1], s.W[i].shape[2]
        lead = hz.shape[:-2]
        if ci > co:
            # narrowing: the product first (Gather(x) W = Gather(x W)), then one gather of the 27
            # co-wide pieces, row r's k-th at nbr[k][r] * 27 + k, and their sum
            hw = (hz @ s.W[i].permute(1, 0, 2).reshape(ci, 27 * co)).reshape(*lead, -1, co)
            return s.B[i] + hw[..., nk, :].reshape(*lead, -1, 27, co).sum(-2)
        # im2col: one gather of the 27 neighbours into [R, 27 * ci], one GEMM
        return s.B[i] + hz[..., nf, :].reshape(*lead, -1, 27 * ci) @ s.W[i].reshape(27 * ci, co)
    def res(s, blk, ci, x, emb, nbr, down=None, cnt=None, up=None, tbu=None):
        scale, shift = torch.chunk(blk.emb_layers(emb), 2, dim=1)
        if down is not None:
            xz = torch.cat([x, torch.zeros(1, x.shape[1], dtype=x.dtype, device=x.device)], 0)
            acc = xz[down[0]]
            for j in range(1, 8):
                acc = acc + xz[down[j]]
            x = acc / cnt
        skip = lambda v: v if isinstance(blk.skip_connection, nn.Identity) else \
            F.linear(v, blk.skip_connection.weight, blk.skip_connection.bias)
        if up is not None:
            # TRELLIS upsamples first (x[up]); the norm, the SiLU, conv1's product and the skip are
            # row-wise, so they run on the parents, and conv1's gather (tbu: each child's neighbours'
            # parents, 0 = absent) does the upsampling too: a quarter of the rows in the big GEMM
            h = s.conv(ci, F.silu(blk.norm1(x)), tbu, zero_first=True)
            sk = skip(x)[..., up, :]
        else:
            h = s.conv(ci, F.silu(blk.norm1(x)), nbr)
            sk = skip(x)
        h = blk.norm2(h) * (1 + scale) + shift
        h = F.silu(h)
        h = s.conv(ci + 1, h, nbr)
        return h + sk
    @staticmethod
    def rms(norm, x):  # [B, L, H, D]: normalize(x) * gamma * scale, as the RMS norm MNNConvert fuses
        # (x * rsqrt(mean(x^2) + eps): one LayerNorm op, not eight), its weight gamma * scale / sqrt(D)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-12) * (norm.gamma * (norm.scale / math.sqrt(x.shape[-1])))
    def attn(s, q, k, v, kmask=None):   # [1, L, H, D] -> [1, L, H*D]
        # softmax(q k^T * scale + mask) v in the form MNNConvert --transformerFuse turns into one
        # Attention op (MNN's flash attention on OpenCL); the cross attention gets a zero mask, as
        # the pattern needs the Add
        sc = 1 / math.sqrt(q.shape[-1])
        if kmask is None:
            kmask = torch.zeros(1, 1, 1, k.shape[1], dtype=q.dtype, device=q.device)
        a = q.permute(0, 2, 1, 3) @ k.permute(0, 2, 3, 1) * sc + kmask
        o = torch.softmax(a, -1) @ v.permute(0, 2, 1, 3)
        return o.permute(0, 2, 1, 3).reshape(q.shape[0], q.shape[1], -1)
    @staticmethod
    def gelu(h):   # tanh GELU as MNNConvert's FuseGeLu matches it (one GELU op, not nine)
        return h * ((torch.tanh((h + torch.pow(h, 3.0) * 0.044715) * 0.7978845608028654) + 1.0) * 0.5)
    def block(s, b, x, mod, ctx, kmask):
        sh1, sc1, g1, sh2, sc2, g2 = b.adaLN_modulation(mod).chunk(6, dim=1)
        H = b.self_attn.num_heads
        h = b.norm1(x) * (1 + sc1[:, None]) + sh1[:, None]
        qkv = F.linear(h, b.self_attn.to_qkv.weight, b.self_attn.to_qkv.bias)
        qkv = qkv.unflatten(-1, (3, H, -1))
        q, k, v = qkv.unbind(2)
        if b.self_attn.qk_rms_norm: q, k = s.rms(b.self_attn.q_rms_norm, q), s.rms(b.self_attn.k_rms_norm, k)
        h = F.linear(s.attn(q, k, v, kmask), b.self_attn.to_out.weight, b.self_attn.to_out.bias)
        x = x + h * g1[:, None]
        h = b.norm2(x)
        ca = b.cross_attn
        q = F.linear(h, ca.to_q.weight, ca.to_q.bias).unflatten(-1, (H, -1))
        kv = F.linear(ctx, ca.to_kv.weight, ca.to_kv.bias).unflatten(-1, (2, H, -1)); k, v = kv.unbind(2)
        if ca.qk_rms_norm: q, k = s.rms(ca.q_rms_norm, q), s.rms(ca.k_rms_norm, k)
        x = x + F.linear(s.attn(q, k, v), ca.to_out.weight, ca.to_out.bias)
        h = b.norm3(x) * (1 + sc2[:, None]) + sh2[:, None]
        fc1, fc2 = b.mlp.mlp[0], b.mlp.mlp[2]
        h = F.linear(s.gelu(F.linear(h, fc1.weight, fc1.bias)), fc2.weight, fc2.bias)
        return x + h * g2[:, None]
    def forward(s, x, nbr64, down, cnt, up, nbr32, pos32, kmask, t, cond):
        m = s.m
        h = F.linear(x, m.input_layer.weight, m.input_layer.bias)
        emb = m.t_embedder(t)
        if m.share_mod: emb = m.adaLN_modulation(emb)
        ib, ob = list(m.input_blocks), list(m.out_blocks)
        assert len(ib) == 2 and len(ob) == 2 and ib[1].downsample and ob[0].upsample
        t64, t32 = s.flat(nbr64), s.flat(nbr32)   # once per table, shared by its convolutions
        h = s.res(ib[0], 0, h, emb, t64); sk0 = h
        h = s.res(ib[1], 2, h, emb, t32, down=down, cnt=cnt); sk1 = h
        # one row of the batch a view: broadcast, without a shape from the input
        # (c - c, not c * 0: MNN OpenCL's BinaryOp of a [B,1,1] with a 0-d constant gives NaN)
        c = cond[:, :1, :]; z = c - c                                 # [B, 1, 1024] zeros
        h = (h + m.pos_embedder(pos32))[None] + z
        for b in m.blocks:
            h = s.block(b, h, emb, cond, kmask)
        up1 = torch.cat([up + 1, up[:1] * 0])   # a 64^3 row (Np = absent) -> its parent's row, 0 = absent
        nfu = up1[t64[0]]
        tbu = (nfu, (nfu.reshape(-1, 27) * 27 + torch.arange(27, dtype=nfu.dtype, device=nfu.device)).reshape(-1))
        h = s.res(ob[0], 4, torch.cat([h, sk1[None] + z], -1), emb, t64, up=up, tbu=tbu)
        h = s.res(ob[1], 6, torch.cat([h, sk0[None] + z[..., :sk0.shape[-1]]], -1), emb, t64)
        h = F.layer_norm(h, (m.out_layer.in_features,))
        return F.linear(h, m.out_layer.weight, m.out_layer.bias)

# spconv 2.3.6's SubMConv3d is wrong on voxels in argwhere's sorted order (dbg_s2d.py: raw spconv,
# 0.97 off; any other order is right) -- and TRELLIS's downsampling sorts them again -- so for the
# reference every submanifold convolution runs on its rows shuffled, then put back
import spconv.pytorch as _spc
from trellis.modules.sparse.conv import conv_spconv as _cs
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
flow = models.from_pretrained(snap + '/ckpts/slat_flow_img_dit_L_64l8p2_fp16').eval()
flow.convert_to_fp32(); flow.float(); flow.dtype = torch.float32; flow = flow.to(dev)
print('use_skip_connection', flow.use_skip_connection, 'share_mod', flow.share_mod, 'qk_rms_norm_cross', flow.blocks[0].cross_attn.qk_rms_norm)
occ = np.load(R + 's1_occ_%s.npy' % tag)
c64 = np.argwhere(occ).astype(np.int32)
tb, N, Np, M, Mp, c32 = tables(c64)
print('N %d -> %d, M %d -> %d' % (N, Np, M, Mp))
g = np.random.default_rng(5)
x = np.zeros((Np, 8), np.float32); x[:N] = g.standard_normal((N, 8))
tok = np.fromfile(R + 'tok_all.bin', np.float32).reshape(-1, 1374, 1024)
t = np.array([800.0], np.float32)
T = lambda a: torch.from_numpy(a).to(dev)
# the real model, on the voxels in a random order (spconv 2.3.6's SubMConv3d is wrong on exactly
# argwhere's x-major sorted order -- dbg_s2c.py -- and right on any other), output put back
perm = np.random.default_rng(11).permutation(N); inv = np.argsort(perm)
st = sp.SparseTensor(feats=T(x[:N][perm]), coords=torch.from_numpy(np.c_[np.zeros(N, np.int32), c64[perm]]).int().to(dev))
condb = np.concatenate([tok[:2], np.zeros_like(tok[:1])])   # views 0, 1 and the unconditional
vr = np.stack([flow(st, T(t), T(condb[i:i + 1])).feats.float().cpu().numpy()[inv] for i in range(3)])

gm = GFlow(flow).to(dev).eval()
args = [T(x), T(tb['nbr64']).long(), T(tb['down']).long(), T(tb['cnt']), T(tb['up']).long(), T(tb['nbr32']).long(),
        T(tb['pos32']), T(tb['kmask']), T(t), T(condb)]
vg = gm(*args).cpu().numpy()[:, :N]
rel = np.linalg.norm(vg - vr) / np.linalg.norm(vr)
print('gather form vs TRELLIS (spconv): rel err %.2e, max %.2e, |v| %.3f' % (rel, np.abs(vg - vr).max(), np.linalg.norm(vr)))
for k, a in [('x', x), ('t', t), ('cond', condb)] + list(tb.items()):
    np.ascontiguousarray(a).tofile(R + 's2b_%s.bin' % k)
np.ascontiguousarray(np.concatenate([vr, np.zeros((3, Np - N, 8), np.float32)], 1)).tofile(R + 's2b_v.bin')
open(R + 's2b_dims.txt', 'w').write('%d %d %d %d\n' % (N, Np, M, Mp))
if os.environ.get('EXPORT', '1') == '1' and rel < 1e-3:
    gm = gm.cpu(); flow.cpu()
    # traced on a small object and a batch of 2: the shapes are dynamic (the full size took 16 GB)
    tbs, Ns, Nps, Ms, Mps, _ = tables(c64[:600])
    xs = np.zeros((Nps, 8), np.float32); xs[:Ns] = x[:Ns]
    a2 = [torch.from_numpy(xs), torch.from_numpy(tbs['nbr64']), torch.from_numpy(tbs['down']), torch.from_numpy(tbs['cnt']),
          torch.from_numpy(tbs['up']), torch.from_numpy(tbs['nbr32']), torch.from_numpy(tbs['pos32']), torch.from_numpy(tbs['kmask']),
          torch.from_numpy(t), torch.from_numpy(condb[:2])]
    class Wrap(nn.Module):   # int32 index inputs, cast inside
        def __init__(s, g): super().__init__(); s.g = g
        def forward(s, x, nbr64, down, cnt, up, nbr32, pos32, kmask, t, cond):
            return s.g(x, nbr64.long(), down.long(), cnt, up.long(), nbr32.long(), pos32, kmask, t, cond)
    os.makedirs(md + '/slatb_onnx', exist_ok=True)
    names = ['x', 'nbr64', 'down', 'cnt', 'up', 'nbr32', 'pos32', 'kmask', 't', 'cond']
    dyn = {'x': {0: 'Np'}, 'nbr64': {1: 'Np'}, 'down': {1: 'Mp'}, 'cnt': {0: 'Mp'}, 'up': {0: 'Np'}, 'nbr32': {1: 'Mp'},
           'pos32': {0: 'Mp'}, 'kmask': {3: 'Mp'}, 'cond': {0: 'B'}, 'v': {0: 'B', 1: 'Np'}}
    t0 = time.time()
    torch.onnx.export(Wrap(gm).eval(), tuple(a2), md + '/slatb_onnx/slatb.onnx', input_names=names, output_names=['v'],
                      dynamic_axes=dyn, opset_version=17, do_constant_folding=True)
    print('(to %s)' % (md + '/slatb_onnx/slatb.onnx'))
    print('exported in %.0f s' % (time.time() - t0))
print('done')
