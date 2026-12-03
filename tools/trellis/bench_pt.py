"""bench_pt.py <fp16|fp32> <xformers|naive> <batched 0|1>: PyTorch timing of TRELLIS's two flows and
the mesh decoder on the same inputs as ref_s1.py / ref_s2.py (8 views, stage 1 SDEdit from t0 = 0.5,
stage 2 25 steps). Each stage runs once to warm up (cuDNN/spconv/xformers choices), then is timed
with cuda synchronisation. batched=1 runs the V views + the unconditional row of a step as one batch.
Checks: stage-1 occupancy IoU against ref/s1_occ_0.5.npy, stage-2 latent against ref/s2_slat_ref.bin
(both fp32 references)."""
import os, sys, glob, time
prec, attn, batched = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.environ['ATTN_BACKEND'] = attn; os.environ['SPARSE_ATTN_BACKEND'] = 'xformers' if attn == 'xformers' else 'xformers'
os.environ.setdefault('SPCONV_ALGO', 'native')
sys.path.insert(0, '/space/bixi/1/users/fangq/tmp/pizzicato/trellis/src'); sys.path.insert(0, '/drives/hoyi1/users/fangq/tmp/trellis/stubs')
import numpy as np, torch
from trellis import models
from trellis.modules import sparse as sp
import spconv.pytorch as _spc
from trellis.modules.sparse.conv import conv_spconv as _cs
_orig = _cs.SparseConv3d.forward
def _shuf(self, x):  # spconv 2.3.6 is wrong on sorted voxels: shuffle the rows, as ref_s2.py does
    if not isinstance(self.conv, _spc.SubMConv3d): return _orig(self, x)
    d = x.data; n = d.features.shape[0]
    perm = torch.randperm(n, device=d.features.device, generator=torch.Generator(device=d.features.device).manual_seed(n)); inv = torch.argsort(perm)
    return x.replace(self.conv(_spc.SparseConvTensor(d.features[perm], d.indices[perm], d.spatial_shape, d.batch_size)).features[inv])
_cs.SparseConv3d.forward = _shuf
torch.set_grad_enabled(False); dev = 'cuda'
snap = glob.glob('/drives/hoyi1/users/fangq/tmp/trellis/hf/hub/models--microsoft--TRELLIS-image-large/snapshots/*')[0]
def load(name):
    m = models.from_pretrained(snap + '/ckpts/' + name).eval()
    if prec == 'fp32':
        m.convert_to_fp32(); m.float(); m.dtype = torch.float32
    return m.to(dev)
def sync(): torch.cuda.synchronize()
R = 'mnn/ref/'
tok = torch.from_numpy(np.fromfile(R + 'tok_all.bin', np.float32).reshape(-1, 1374, 1024)).to(dev); V = tok.shape[0]
neg = torch.zeros_like(tok[:1])
STEPS, RT = 25, 3.0
ts = np.linspace(1, 0, STEPS + 1); ts = RT * ts / (1 + (RT - 1) * ts)
print('%s, attention %s, %s, %s' % (prec, attn, 'batched' if batched else 'one view per call', torch.cuda.get_device_name()))

# ---- stage 1 ----
enc, dec, flow = load('ss_enc_conv3d_16l8_fp16'), load('ss_dec_conv3d_16l8_fp16'), load('ss_flow_img_dit_L_16l8_fp16')
noise = torch.from_numpy(np.fromfile(R + 'noise.bin', np.float32).reshape(1, 8, 16, 16, 16)).to(dev)
occ = torch.from_numpy(np.load('run1/occ64.npy')).float()[None, None].to(dev)
def stage1():
    z0 = enc(occ, sample_posterior=False)
    tstart = ts[ts <= 0.5 + 1e-9][0]
    x = (1 - tstart) * z0 + (1e-5 + (1 - 1e-5) * tstart) * noise
    passes = 0
    for t, tp in zip(ts[:-1], ts[1:]):
        if t > tstart + 1e-9: continue
        guided = 0.5 <= t <= 1.0
        if batched:
            c = torch.cat([tok, neg]) if guided else tok
            vb = flow(x.expand(c.shape[0], -1, -1, -1, -1), torch.full((c.shape[0],), 1000.0 * t, device=dev), c)
            vc = vb[:V].mean(0, keepdim=True)
            v = (1 + 7.5) * vc - 7.5 * vb[V:] if guided else vc
        else:
            tt = torch.tensor([1000.0 * t], device=dev)
            vc = sum(flow(x, tt, tok[i:i + 1]) for i in range(V)) / V
            v = (1 + 7.5) * vc - 7.5 * flow(x, tt, neg) if guided else vc
        passes += V + guided
        x = x - float(t - tp) * v
    return x, passes
for rep in range(2):
    sync(); t0 = time.time(); x, passes = stage1(); sync(); tf = time.time() - t0
    lg = dec(x); sync(); td = time.time() - t0 - tf
o = (lg[0, 0] > 0).cpu().numpy(); r = np.load(R + 's1_occ_0.5.npy')
print('stage 1: flow %.2f s (%d passes), encoder + decoder %.2f s; %d voxels, IoU with the fp32 reference %.4f' % (
    tf, passes, td, o.sum(), (o & r).sum() / (o | r).sum()))
del enc, dec, flow; torch.cuda.empty_cache()

# ---- stage 2 ----
occ = np.load(R + 's1_occ_0.5.npy'); c64 = np.argwhere(occ).astype(np.int32); N = len(c64)
xn = torch.from_numpy(np.fromfile(R + 'noise2.bin', np.float32).reshape(N, 8)).to(dev)
coords = torch.from_numpy(np.c_[np.zeros(N, np.int32), c64]).int().to(dev)
flow = load('slat_flow_img_dit_L_64l8p2_fp16')
def coords_b(B): return torch.cat([torch.cat([torch.full((N, 1), b, dtype=torch.int32, device=dev), coords[:, 1:]], 1) for b in range(B)])
cb = {V: coords_b(V), V + 1: coords_b(V + 1)}
def stage2():
    x = xn.clone(); passes = 0
    for t, tp in zip(ts[:-1], ts[1:]):
        guided = 0.5 <= t <= 1.0
        if batched:
            c = torch.cat([tok, neg]) if guided else tok; B = c.shape[0]
            vb = flow(sp.SparseTensor(feats=x.repeat(B, 1), coords=cb[B]), torch.full((B,), 1000.0 * t, device=dev), c).feats.view(B, N, -1)
            vc = vb[:V].mean(0)
            if guided: vc = (1 + 3.0) * vc - 3.0 * vb[V]
        else:
            tt = torch.tensor([1000.0 * t], device=dev)
            st = lambda f: sp.SparseTensor(feats=f, coords=coords)
            vc = sum(flow(st(x), tt, tok[i:i + 1]).feats for i in range(V)) / V
            if guided: vc = (1 + 3.0) * vc - 3.0 * flow(st(x), tt, neg).feats
        passes += V + guided
        x = x - float(t - tp) * vc
    return x, passes
for rep in range(2):
    sync(); t0 = time.time(); x, passes = stage2(); sync(); tf = time.time() - t0
ref = torch.from_numpy(np.fromfile(R + 's2_slat_ref.bin', np.float32).reshape(N, 8)).to(dev)
print('stage 2: flow %.2f s (%d passes, %d voxels); latent vs the fp32 reference: rel err %.2e' % (
    tf, passes, N, ((x.float() - ref).norm() / ref.norm()).item()))
del flow; torch.cuda.empty_cache()
std = torch.tensor([2.377650737762451, 2.386378288269043, 2.124418020248413, 2.1748552322387695, 2.663944721221924, 2.371192216873169, 2.6217446327209473, 2.684523105621338], device=dev)
mean = torch.tensor([-2.1687545776367188, -0.004347046371549368, -0.13352349400520325, -0.08418072760105133, -0.5271206498146057, 0.7238689064979553, -1.1414450407028198, 1.2039363384246826], device=dev)
slat = x.float() * std + mean
mdec = load('slat_dec_mesh_swin8_B_64l8m256c_fp16')
from trellis.models.structured_latent_vae.base import SparseTransformerBase
for rep in range(2):
    sync(); t0 = time.time()
    h = SparseTransformerBase.forward(mdec, sp.SparseTensor(feats=slat, coords=coords))
    for blk in mdec.upsample: h = blk(h)
    f = mdec.out_layer(h.type(slat.dtype)); sync(); tm = time.time() - t0
print('mesh decoder: %.2f s, %d fine voxels' % (tm, f.feats.shape[0]))
print('peak GPU memory %.0f MB' % (torch.cuda.max_memory_allocated() / 2 ** 20))
