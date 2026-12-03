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
GELU into its tanh approximation, 1% off at the output. (The VAE files must not
have `_dec` in their names: pzai's loader takes those for SAM's decoders.)

The two flow transformers (`trellis_flow.mnn`, `trellis_slatb.mnn`) also take
`--transformerFuse`: their attention is exported as softmax(q k^T * s + mask) v
(the cross attention with a zero mask), which that turns into MNN's Attention
op, their tanh GELU as x * ((tanh((x + 0.044715 x^3) * 0.79788) + 1) * 0.5),
which MNN fuses into one GELU, and their q / k norms (normalize(x) * gamma * s) as
x * rsqrt(mean(x^2) + eps) * gamma * s / sqrt(D), which it fuses into one RMS
LayerNorm (an MNNConvert before e2c338c7 folds the per-head gamma wrongly into it:
2.6e-2 off). In stage 2 each submanifold convolution is one gather of the 27
neighbours and one GEMM (im2col; a narrowing one: its product, then one gather
of the 27 pieces and a sum), the index tables flattened once per resolution, and
the first convolution after the upsampling runs its product on the parents (its
gather takes each child's neighbours' parents): a quarter of the rows. This needs an MNNConvert from NeuroJSON/MNN pz-fast-weight-pack at e2c338c7
or later and a libMNN at e87877d6 or later (1c54394b: faster, less memory), built with
MNN_SUPPORT_TRANSFORMER_FUSE: the general Attention (cross attention, key masks:
8f6538ee; flash attention on OpenCL 5c28b0bb), the 1x1 convolutions on NVIDIA's
tensor cores (b22bd2d2), the Interpreter::GPU_TENSOR_CORES opt-in for both
(e87877d6) and a converter fix (FuseFmhaV2 aborted on stage 1's self attention,
b91f5fec).

pzai opts the flow transformers and the mesh decoder into the tensor cores
(fp16 operands, fp32 sums, as TRELLIS runs them itself); every other model stays
fp32 on NVIDIA (AnySplat's object came out half its size in fp16). A run on an
RTX 4090: stage 1's flow 589 -> 69 ms, stage 2's batched flow (2 views and the
unconditional row) 736 -> 105 ms, 3-5e-4 off TRELLIS's fp32 model
(PZ_AI_PRECISION=high keeps fp32). The 8-photo test (AnySplat + TRELLIS
completion) went 200 s -> 58 s with warm caches (the first run after an MNN
update also compiles the new kernels and retunes); the same voxels, the mesh
moved by a median 1e-7, 99% within 4.3e-4, at most 4e-3 (the box diagonal is
0.72; a TSDF cell 1.45e-3).

Stage 2's sparse 3-D networks are exported in a gather form: each submanifold
3x3x3 convolution is sum_k Gather(x, nbr[k]) @ W_k with the neighbour tables
built in C (core/pzai.cpp), the pooling and the subdivision Gathers too, the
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
- the unbatched stage-2 flow (`export_s2.py`) and the decoder run the attention
  over a fixed number of equal chunks of queries (4 in the flow, 32 in the
  decoder: MNN's OpenCL batched MatMul failed on a 1 GB score tensor) whose size
  follows the input, so the voxels are padded to a multiple of 32 (a loop over
  a size would be unrolled at the export size). The fused flows store no score
  tensor and need no chunks.
- the batched stage-2 flow (`export_s2b.py`) makes its batch-wide zeros as
  c - c, not c * 0: MNN's OpenCL BinaryOp of a [B, 1, 1] tensor with a 0-d
  constant gives NaN. It also needs an MNN with the batch_gather bounds fix
  (NeuroJSON/MNN pz-fast-weight-pack, bcceaca2): GPU tuning at resize time
  runs the gathers on unset indices, and the old kernel read past its input on
  the batched sizes (the NVIDIA queue failed, resizeSession segfaulted).
