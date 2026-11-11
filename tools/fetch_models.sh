#!/usr/bin/env bash
# Maintainers: download Pizzicato's AI models (ONNX, from their public
# releases), check their sha256, and convert them to fp16 .mnn with MNN's
# converter (`pip install MNN` provides `mnnconvert`). tools/package_models.sh
# then zips them into the bundles the app downloads on first use; users do
# not need this script.
#
#   tools/fetch_models.sh [name ...]      # default: all
#
# PZ_MODELS      where the .mnn files go (default ~/.local/share/pizzicato/models)
# PZ_MODELS_SRC  where the downloads go  (default $PZ_MODELS/src)
#
# Every model here has a GPL-compatible licence (listed per entry).
set -euo pipefail

PZ_MODELS="${PZ_MODELS:-$HOME/.local/share/pizzicato/models}"
SRC="${PZ_MODELS_SRC:-$PZ_MODELS/src}"
CONVERT="${MNNCONVERT:-$(command -v mnnconvert || command -v MNNConvert || true)}"
mkdir -p "$PZ_MODELS" "$SRC"
HF=https://huggingface.co
QAI=https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models

fetch() { # url dest sha256
    local url=$1 dest=$2 sum=$3
    mkdir -p "$(dirname "$dest")"
    if [[ ! -f "$dest" ]] || ! echo "$sum  $dest" | sha256sum -c --quiet - 2>/dev/null; then
        echo "[fetch_models] $url"
        curl -fL --retry 3 -o "$dest.part" "$url"
        mv "$dest.part" "$dest"
    fi
    echo "$sum  $dest" | sha256sum -c --quiet - || { echo "checksum mismatch: $dest" >&2; exit 1; }
}

convert() { # onnx mnn
    local onnx=$1 out="$PZ_MODELS/$2"
    [[ -f "$out" && "$out" -nt "$onnx" ]] && return 0
    [[ -n "$CONVERT" ]] || { echo "mnnconvert not found (pip install MNN)" >&2; exit 1; }
    echo "[fetch_models] converting $(basename "$onnx") -> $2"
    "$CONVERT" -f ONNX --modelFile "$onnx" --MNNModel "$out" --bizCode pizzicato --fp16 >"$out.log" 2>&1
}

model_nafnet() { # denoise, default (MIT, megvii-research/NAFNet SIDD width64; export by Qualcomm AI Hub)
    fetch "$QAI/nafnet_denoise/releases/v0.66.0/nafnet_denoise-onnx-float.zip" "$SRC/nafnet/nafnet.zip" \
        d4278669af02a04320389dbd8fd3d1a24c06f887701a2735d2b311fdff27ac62
    (cd "$SRC/nafnet" && unzip -oq nafnet.zip)
    convert "$SRC/nafnet/nafnet_denoise-onnx-float/nafnet_denoise.onnx" nafnet_sidd.mnn
}

model_scunet() { # denoise, high quality (Apache-2.0, cszn/SCUNet color_real_psnr)
    local u=$HF/Heliosoph/scunet-onnx/resolve/main
    fetch "$u/scunet_color_real_psnr.onnx" "$SRC/scunet/scunet_color_real_psnr.onnx" \
        231be201ab413dbc999d7951caa9844846b93a12a40a41e037d6b5888ed4e88c
    fetch "$u/scunet_color_real_psnr.onnx.data" "$SRC/scunet/scunet_color_real_psnr.onnx.data" \
        98825ea1210b641c71e5f052f582c70c49fd44b35387ebe2c034268c17df3feb
    convert "$SRC/scunet/scunet_color_real_psnr.onnx" scunet_real.mnn
}

model_deblur() { # camera shake / motion blur (MIT, megvii-research/NAFNet GoPro width32)
    # Exported from the official weights (mirrored on Hugging Face) with
    # tools/export_nafnet.py at 512 px tiles: at 256 a large shake gets ghost
    # edges. Needs torch + onnx: PZ_TORCH_PYTHON, default python3.
    local py="${PZ_TORCH_PYTHON:-python3}" d="$SRC/nafnet_gopro"
    fetch "$HF/mikestealth/nafnet-models/resolve/main/NAFNet-GoPro-width32.pth" "$d/NAFNet-GoPro-width32.pth" \
        19394e6155d12ef6371d1d57496f87f0ec88f92bdffa27c0792690722d5d1a5c
    [[ -f "$d/nafnet_gopro_w32_512.onnx" ]] ||
        "$py" "$(dirname "$0")/export_nafnet.py" "$d/NAFNet-GoPro-width32.pth" 32 "$d/nafnet_gopro_w32_512.onnx" 512
    convert "$d/nafnet_gopro_w32_512.onnx" nafnet_gopro_w32.mnn
}

model_depth() { # lens blur depth maps (Apache-2.0, Depth Anything V2 Small; ONNX export by onnx-community)
    # Only the Small model is Apache-2.0 (Base/Large are CC BY-NC). MNN
    # mis-converts its dynamic shapes: fix the input to 518 x 518 and
    # simplify first (python3 onnx + onnxsim).
    local d="$SRC/depth"
    fetch "$HF/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx" \
        "$d/model.onnx" afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c
    [[ -f "$d/depth_518.onnx" ]] || python3 - "$d" <<'PY'
import sys, onnx, onnxsim
d = sys.argv[1]
m = onnx.load(d + "/model.onnx")
for k, v in enumerate([1, 3, 518, 518]):
    x = m.graph.input[0].type.tensor_type.shape.dim[k]; x.ClearField("dim_param"); x.dim_value = v
m, ok = onnxsim.simplify(m)
assert ok
onnx.save(m, d + "/depth_518.onnx")
PY
    convert "$d/depth_518.onnx" depth_anything_v2s.mnn
}

model_esrgan() { # super-resolution x4 (BSD-3, xinntao/Real-ESRGAN general-x4v3; export by Qualcomm AI Hub)
    fetch "$QAI/real_esrgan_general_x4v3/releases/v0.66.0/real_esrgan_general_x4v3-onnx-float.zip" \
        "$SRC/esrgan/esrgan.zip" fc094329b24a00c936ebc1cc4c51bc59633e7dc36f4a553344342171cbd3c7cf
    (cd "$SRC/esrgan" && unzip -oq esrgan.zip)
    convert "$SRC/esrgan/real_esrgan_general_x4v3-onnx-float/real_esrgan_general_x4v3.onnx" esrgan_x4v3.mnn
}

model_esrgan_plus() { # sharp super-resolution x4 (BSD-3, xinntao/Real-ESRGAN x4plus)
    # Exported from the official release with tools/export_restore.py at
    # 128 px tiles (512 px out). Needs torch + onnx: PZ_TORCH_PYTHON.
    local py="${PZ_TORCH_PYTHON:-python3}" d="$SRC/esrgan_plus"
    fetch "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth" \
        "$d/RealESRGAN_x4plus.pth" 4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1
    [[ -f "$d/esrgan_x4plus_t128.onnx" ]] ||
        "$py" "$(dirname "$0")/export_restore.py" esrgan "$d/RealESRGAN_x4plus.pth" "$d/esrgan_x4plus_t128.onnx" 128
    convert "$d/esrgan_x4plus_t128.onnx" esrgan_x4plus.mnn
}

model_gfpgan() { # face restoration (Apache-2.0, TencentARC/GFPGAN v1.4; trained on FFHQ, CC BY-NC-SA)
    # Exported from the official release with tools/export_restore.py at
    # 512 px. Needs torch + onnx: PZ_TORCH_PYTHON. Uses YuNet (model_faces).
    local py="${PZ_TORCH_PYTHON:-python3}" d="$SRC/gfpgan"
    fetch "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth" \
        "$d/GFPGANv1.4.pth" e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad
    [[ -f "$d/gfpgan_v14.onnx" ]] ||
        "$py" "$(dirname "$0")/export_restore.py" gfpgan "$d/GFPGANv1.4.pth" "$d/gfpgan_v14.onnx"
    convert "$d/gfpgan_v14.onnx" gfpgan_v14.mnn
}

model_mobilesam() { # subject selection (Apache-2.0 MobileSAM; ONNX export by Acly, MIT)
    local u=$HF/Acly/MobileSAM/resolve/main
    fetch "$u/mobile_sam_image_encoder.onnx" "$SRC/mobilesam/mobile_sam_image_encoder.onnx" \
        580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749
    fetch "$u/sam_mask_decoder_single.onnx" "$SRC/mobilesam/sam_mask_decoder_single.onnx" \
        93915fc7c993ab9d59ab8c9ccd3bce37f7509c81ab4150a74abd4d2abbd8570d
    # MNN mis-converts their dynamic shapes: fix them first (python3 onnx).
    # The encoder takes 1024 x 1024 (Pizzicato pads with SAM's mean colour);
    # the decoder is converted once per point count, 2..6 (clicks + 1 pad).
    python3 - "$SRC/mobilesam" <<'PY'
import sys, onnx
d = sys.argv[1]
m = onnx.load(d + "/mobile_sam_image_encoder.onnx")
for k, v in enumerate([1024, 1024, 3]):
    x = m.graph.input[0].type.tensor_type.shape.dim[k]; x.ClearField("dim_param"); x.dim_value = v
onnx.save(m, d + "/mobile_sam_image_encoder_1024.onnx")
for n in range(2, 7):
    m = onnx.load(d + "/sam_mask_decoder_single.onnx")
    for i in m.graph.input:
        if i.name in ("point_coords", "point_labels"):
            x = i.type.tensor_type.shape.dim[1]; x.ClearField("dim_param"); x.dim_value = n
    onnx.save(m, d + "/sam_mask_decoder_%dpt.onnx" % n)
PY
    convert "$SRC/mobilesam/mobile_sam_image_encoder_1024.onnx" mobilesam_enc.mnn
    for n in 2 3 4 5 6; do
        convert "$SRC/mobilesam/sam_mask_decoder_${n}pt.onnx" mobilesam_dec$n.mnn
    done
}

model_lama() { # object removal (Apache-2.0, big-lama; ONNX export by Carve)
    fetch "$HF/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx" "$SRC/lama/lama_fp32.onnx" \
        1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6
    convert "$SRC/lama/lama_fp32.onnx" lama.mnn
}

model_clip() { # search by description (MIT, OpenAI CLIP ViT-B/32; ONNX export by Xenova)
    local u=$HF/Xenova/clip-vit-base-patch32/resolve/main
    fetch "$u/onnx/vision_model.onnx" "$SRC/clip/vision_model.onnx" \
        fd6e1402a588279d1723c7534d4bcba5bc0b14b47dfab0e46f8c47b8270d7d40
    fetch "$u/onnx/text_model.onnx" "$SRC/clip/text_model.onnx" \
        3f6571f5bad13a97c469c1622e1cfc4d9aef78b79fdbfcff804ca357bfada8cc
    fetch "$u/vocab.json" "$SRC/clip/vocab.json" 5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363
    fetch "$u/merges.txt" "$SRC/clip/merges.txt" 9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a
    convert "$SRC/clip/vision_model.onnx" clip_vision.mnn
    convert "$SRC/clip/text_model.onnx" clip_text.mnn
    cp "$SRC/clip/vocab.json" "$PZ_MODELS/clip_vocab.json"
    cp "$SRC/clip/merges.txt" "$PZ_MODELS/clip_merges.txt"
}

model_faces() { # People: YuNet detection (MIT) and SFace recognition (Apache-2.0), OpenCV zoo
    fetch "$HF/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx" \
        "$SRC/face/yunet.onnx" 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
    fetch "$HF/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx" \
        "$SRC/face/sface.onnx" 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79
    convert "$SRC/face/yunet.onnx" face_yunet.mnn
    convert "$SRC/face/sface.onnx" face_sface.mnn
}

model_smolvlm() { # scene captions (Apache-2.0, HuggingFaceTB/SmolVLM-256M-Instruct)
    # Exported with MNN-LLM's llmexport.py (8-bit weights) into
    # $PZ_MODELS/smolvlm256m/. Needs a Python with torch (the CPU build is
    # enough) and transformers 4.5x: PZ_LLM_PYTHON, default python3; and
    # MNN's source tree (tools/fetch_mnn.sh unpacks it): PZ_MNN_SRC.
    local out="$PZ_MODELS/smolvlm256m" py="${PZ_LLM_PYTHON:-python3}"
    [[ -f "$out/visual.mnn" && -f "$out/llm.mnn" ]] && return 0
    local rev=7e3e67edbbed1bf9888184d9df282b700a323964
    local u=$HF/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/$rev d="$SRC/smolvlm256m" f
    fetch "$u/model.safetensors" "$d/model.safetensors" \
        74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e
    for f in config.json generation_config.json preprocessor_config.json processor_config.json \
        chat_template.json tokenizer.json tokenizer_config.json special_tokens_map.json \
        added_tokens.json vocab.json merges.txt; do
        [[ -f "$d/$f" ]] || curl -fL --retry 3 -o "$d/$f" "$u/$f"
    done
    local mnnsrc="${PZ_MNN_SRC:-$(ls -d "$(cd "$(dirname "$0")/.." && pwd)"/third_party/mnn-build/MNN-*/ 2>/dev/null | head -1)}"
    [[ -f "$mnnsrc/transformers/llm/export/llmexport.py" ]] ||
        { echo "MNN source not found: set PZ_MNN_SRC (tools/fetch_mnn.sh unpacks it)" >&2; exit 1; }
    "$py" -c 'import torch, transformers' ||
        { echo "smolvlm needs torch + transformers: set PZ_LLM_PYTHON" >&2; exit 1; }
    echo "[fetch_models] exporting SmolVLM-256M -> smolvlm256m/"
    # (from $d: the exporter leaves an .export.log in the current directory)
    (cd "$d" && "$py" "$mnnsrc/transformers/llm/export/llmexport.py" --path "$d" --export mnn \
        --quant_bit 8 --quant_block 64 --dst_path "$out" --mnnconvert "${CONVERT:-none}") \
        >"$out.log" 2>&1
    rm -rf "$out/onnx"
}

ALL=(nafnet scunet deblur depth esrgan esrgan_plus mobilesam lama clip faces gfpgan smolvlm)
for m in "${@:-${ALL[@]}}"; do
    "model_$m"
done
echo "[fetch_models] models in $PZ_MODELS"
