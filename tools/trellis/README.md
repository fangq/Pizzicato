# TRELLIS-image-large on MNN

The scripts that made Pizzicato's TRELLIS models (TRELLIS-image-large, MIT,
microsoft/TRELLIS-image-large on Hugging Face; DINOv2 ViT-L/14-reg, Apache-2.0).
They import a TRELLIS checkout and read the Hugging Face snapshot; the paths at
the top of each are this machine's (a venv with torch 2.4, spconv 2.3.6,
xformers, onnx 1.16). Each checks its export against TRELLIS's PyTorch models
and writes reference inputs and outputs for the C side.

| script | ONNX | MNN file (in the model folder) |
|---|---|---|
| `export_s1.py <run> <out>` | `dino.onnx`, `flow_onnx/flow.onnx`, `enc.onnx`, `dec.onnx` | `trellis_dino.mnn`, `trellis_flow.mnn` (+ `.weight`), `trellis_ssenc.mnn`, `trellis_ssdec.mnn` |
| `export_s2.py <out>` | `slat_onnx/slat.onnx` | `trellis_slat.mnn` (+ `.weight`) |
| `export_s2dec.py <out>` | `dec_onnx/sdec.onnx` | `trellis_sdec.mnn` |
| `export_s2b.py <out>` | `slatb_onnx/slatb.onnx` | `trellis_slatb.mnn` (+ `.weight`; optional: stage 2's flow with the views batched, one run a step) |

Convert each with

    MNNConvert -f ONNX --modelFile X.onnx --MNNModel trellis_X.mnn --bizCode pz --useGeluApproximation 0

`--useGeluApproximation 0` matters: by default MNN fuses DINOv2's exact (erf)
GELU into its tanh approximation, 1% off at the output.

The mesh. By default the object's seen sides are the photos' (AnySplat's depth
maps fused into a TSDF, marching tetrahedra) and TRELLIS fills only what they
did not see. With `pzai_cli --trellis-surface` (the 3-D dialog's "Use
TRELLIS's smoother surface") the whole object is TRELLIS's own surface instead:
SurfaceNets (`core/pzsurfnet.c`, gpu_brain2mesh's grayscale extractor, its body
`b2m_surfnet_body.cl` vendored unchanged) of the mesh decoder's 257^3 signed
distance, 80 Taubin sweeps with each vertex kept within half a cell, coloured
from the views (a depth test, depth edges skipped), in place of the photos'
triangles in the object's cube above its base; the table stays the photos'.
Stage 1 then starts at t0 = 0.7 (0.5 when filling in; `PZ_TRELLIS_T0`
overrides): the best of the Python variants (run1's sde0.7). As smooth as
TRELLIS's FlexiCubes on the 8-photo test (the angle between neighbouring
triangles: median 3.3 against FlexiCubes' 3.5 degrees, 3.3% against 3.4% over
30; the photos' surface 8.2 degrees, 14.3%), 1 s more. FlexiCubes' own vertex
offsets (24 of the decoder's 101 channels) are not exported: the relaxation
does their job.

Add `--fp16Lossless` (MNN a95a6fd6 or later) for every model but DINOv2: TRELLIS
ships fp16 weights, which the export widens to float, so storing them in half
float loses nothing (the same voxels and mesh) and halves the files, 5.5 to
2.8 GB. Not `--fp16`: that also rounds the float constants (the stage-1 flow's
position embedding), which moves the mesh by up to 0.5%. DINOv2's weights are
true float32 and stay as they are. With 1d23530e the half weights load as fast
as float ones. (The VAE files must not
have `_dec` in their names: pzai's loader takes those for SAM's decoders.)

The two flow transformers (`trellis_flow.mnn`, `trellis_slatb.mnn`) also take
`--transformerFuse`: their attention is exported as softmax(q k^T * s + mask) v
(the cross attention with a zero mask), which that turns into MNN's Attention
op, their tanh GELU as x * ((tanh((x + 0.044715 x^3) * 0.79788) + 1) * 0.5),
which MNN fuses into one GELU, and their q / k norms (normalize(x) * gamma * s) as
x * rsqrt(mean(x^2) + eps) * gamma * s / sqrt(D), which it fuses into one RMS
LayerNorm (an MNNConvert before e2c338c7 folds the per-head gamma wrongly into it:
2.6e-2 off). The mesh decoder takes `--transformerFuse` too: its swin attention
is one Attention a block with the window mask ([1, 1, Np, Np], built once a
shift) and no query chunks; it outputs only the 8 signed distances a voxel of
its output layer's 101 channels (pzai reads the channel count from the model).

Stage 2's submanifold convolutions (the flow's and the decoder's) are
SparseConv3D nodes (a custom ONNX op, `_SpConv` in the scripts): MNN's gather
GEMM, the 27 neighbours' rows read straight into one tensor-core GEMM. Both
flows' transformer linear layers are SparseConv3D nodes without a table
(`_SpLin`): the same GEMM on row-major rows, without the conversions to and
from NC4HW4 a 1x1 Convolution costs. The first
convolution after each subdivision reads the parents' rows through the
children's neighbours' parents (the flow: `up` gathered by the table, the
decoder: `nbr // 8`): an eighth of the rows. Models from these scripts need an
MNNConvert and a libMNN from NeuroJSON/MNN pz-fast-weight-pack at 4df36468 or
later (42a50808 for the timings below: the GEMMs' launch order 4ef57097, the
batch-of-one Conv3D fix 52150d19, KEEP_SESSION_INPUTS 284fb6b3, which pzai sets
for TRELLIS so the batched flow uploads only the latent and the time a step), built with MNN_SUPPORT_TRANSFORMER_FUSE, and `--saveExternalData` for
the flows and the decoder (the decoder now has a `.weight` file too):

- SparseConv3D (d85e20b8; without a table c2649bae; its weights external,
  4df36468);
- the general Attention for every Attention without a KV cache, and its CPU
  decomposition split by heads (22d3f9cb; the decoder's 12 heads of 8320 x 8320
  scores crashed it);
- Conv3D on OpenCL's own kernel instead of an im2col (7b81d320: the stage-1
  encoder and decoder 7x faster);
- before those: the general Attention and OpenCL's flash attention (8f6538ee,
  5c28b0bb), the 1x1 convolutions on NVIDIA's tensor cores (b22bd2d2, 1c54394b),
  the Interpreter::GPU_TENSOR_CORES opt-in (e87877d6), converter fixes
  (FuseFmhaV2 aborted on stage 1's self attention, b91f5fec; the RMS gamma,
  e2c338c7).

pzai opts the flow transformers and the mesh decoder into the tensor cores
(fp16 operands, fp32 sums, as TRELLIS runs them itself); every other model stays
fp32 on NVIDIA (AnySplat's object came out half its size in fp16).

On an RTX 4090, the same inputs (8 views, 8295 voxels), warm caches:

| step | PyTorch fp32 | PyTorch fp16 + xformers (TRELLIS's own) | MNN OpenCL |
|---|---|---|---|
| stage-1 flow (48 passes) | 16.1 s | 2.1 s | 3.0 s |
| stage-1 encoder + decoder | 0.02 s | 0.01 s | 0.2 s |
| stage-2 flow (25 steps, views batched in MNN) | 20.9 s | 11.5 s (6.4 s batched) | 8.2 s |
| mesh decoder | 0.15 s | 0.06 s | 0.4 s (resize included) |

(`bench_pt.py` timed PyTorch.) The flows are 2-3e-4 off TRELLIS's fp32 models
(PyTorch fp16: 7e-4; PZ_AI_PRECISION=high keeps fp32), the decoder's signed
distances 2.7e-3 (its fp16 linear layers; 1.4e-4 in fp32). The 8-photo test
(AnySplat + TRELLIS completion) went 200 s -> 34 s with warm caches (42a50808
also cut AnySplat's 16 s backbone session creation to 6 s) (the first
run after an MNN update also compiles the new kernels and retunes); the same
voxels, the mesh 99% within 4.1e-4 of the fp32 one, at most 4e-3 (the box
diagonal is 0.72; a TSDF cell 1.45e-3).

Stage 2's sparse 3-D networks are exported in a gather form: the neighbour
tables built in C (core/pzai.cpp), each submanifold 3x3x3 convolution
sum_k x[nbr[k]] @ W_k (one SparseConv3D; `export_s2.py`, the unbatched flow,
still as Gathers and MatMuls), the pooling and the subdivision Gathers, the
(shifted-)window attention dense with a mask. What the exports had to match:

- spconv 2.3.6's SubMConv3d is wrong on voxels in exactly the x-major sorted
  order torch.argwhere gives (and TRELLIS's downsampling gives again), right on
  any other: the references run every convolution on its rows shuffled.
- spconv reads a 1x1 SubMConv3d's (Cout, 1, 1, 1, Cin) weight's memory as
  [Cin, Cout].
- TRELLIS's 2x mean pooling (scatter_reduce, include_self) counts its zero
  start: sum / (children + 1).
- MNN's OpenCL gets the last rows of a MatMul wrong when the row count is not a
  multiple of 4, so the voxels are padded to a multiple of 8 (masked out of the
  attention, the group norms over the real rows by pre-scaled masks: MNN's
  OpenCL also divides by a scalar input as if by infinity).
- the unbatched stage-2 flow (`export_s2.py`) runs the attention over 4 equal
  chunks of queries (MNN's OpenCL batched MatMul failed on a 1 GB score tensor)
  whose size follows the input, so the voxels are padded to a multiple of 32 (a
  loop over a size would be unrolled at the export size). The fused models
  store no score tensor and need no chunks.
- MNN's OpenCL gets integer arithmetic with a scalar constant wrong
  (up[:1] - up[:1] - 1 came out 0): the flow's absent parent is the row count,
  from the shape.
- the batched stage-2 flow (`export_s2b.py`) makes its batch-wide zeros as
  c - c, not c * 0: MNN's OpenCL BinaryOp of a [B, 1, 1] tensor with a 0-d
  constant gives NaN. It also needs an MNN with the batch_gather bounds fix
  (NeuroJSON/MNN pz-fast-weight-pack, bcceaca2): GPU tuning at resize time
  runs the gathers on unset indices, and the old kernel read past its input on
  the batched sizes (the NVIDIA queue failed, resizeSession segfaulted).
