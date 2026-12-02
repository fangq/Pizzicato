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
- the attention runs over chunks of queries (MNN's OpenCL fails on the
  1 GB [16, 4096, 4096] score tensor of stage 1); in stage 2 a fixed number of
  equal chunks (4 in the flow, 32 in the decoder) whose size follows the input,
  so the voxels are padded to a multiple of 32 (a loop over a size would be
  unrolled at the export size).
- the batched stage-2 flow (`export_s2b.py`) makes its batch-wide zeros as
  c - c, not c * 0: MNN's OpenCL BinaryOp of a [B, 1, 1] tensor with a 0-d
  constant gives NaN. It also needs an MNN with the batch_gather bounds fix
  (NeuroJSON/MNN pz-fast-weight-pack, bcceaca2): GPU tuning at resize time
  runs the gathers on unset indices, and the old kernel read past its input on
  the batched sizes (the NVIDIA queue failed, resizeSession segfaulted).
