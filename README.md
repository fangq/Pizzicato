# Pizzicato

A fast, non-destructive photo manager and editor for Linux, in the spirit of
Picasa 3. Written in Free Pascal/Lazarus (UI) with a small C core (decoding and
pixel kernels).

* **Never touches your photos.** Edits are stored in the per-folder
  `.picasa.ini` files, in Picasa's own format, so edits made in Picasa
  show up in Pizzicato and the other way round. A folder without a
  `.picasa.ini` gets a `.pizzi.ini` instead, so Pizzicato never creates
  Picasa's file.
* **Picasa-style library**: every folder in one continuous scroll with folder
  headers, a year/folder tree, a thumbnail size slider, stars, and a
  "Starred only" filter. Hide/Unhide (Picasa's `hidden=yes`) takes photos out
  of the library, and the "Hidden" toggle shows them again with a crossed-eye
  mark.
* **Photo tray, as in Picasa**: the selection (click, Ctrl+click, Shift+click
  across folders, Ctrl+A for a folder) plus photos *held* with the pin. Star,
  rotate, tag and export act on everything in the tray. A blue strip sums it up
  (count, dates, size on disk).
* **Properties and tags** in a right-hand panel. The properties of the tray
  are shown Picasa-style, with "(n)" counts and date ranges; EXIF is read in the
  background. Tags are Picasa's `keywords=` in `.picasa.ini`, and the search box
  matches folders, tags and file names.
* **Picasa's edit view**:
  * Basic Fixes as icon tiles (Crop, Straighten with a levelling grid, I'm
    Feeling Lucky, Auto Contrast, Auto Color), with Fill Light below.
  * Tuning and Effects tabs as in Picasa, and an AI tab for the neural-network
    tools (below). 1:1, Undo, Redo and Undo All are on the bottom bar next to
    Star, Rotate, Tag and Export, which act on the photo being edited.
  * A main menu (File, Edit, View, Photo, Fix, AI, Help) reaches most of what
    the buttons do; Help lists the keyboard shortcuts.
  * A live Histogram & Camera Information box.
  * A "Make a caption!" line under the photo, stored as Picasa's `caption=`.
  * A Tags panel: type a tag and press +, see the photo's tags, and use ten
    Quick Tags (the gear configures them). A Quick Tag is bold when every photo
    in the tray has it, and clicking it adds or removes the tag.
* **Context menus**:
  * On a photo (library or full view): open, open with the default
    application, star, rotate, tag, hold, copy/paste/undo edits (Picasa's
    "copy all effects"), hide/unhide, export, copy the path, show in the file
    manager, delete from disk, properties.
  * **Delete from Disk** (also the Delete key) asks first, then moves the
    files to the desktop trash with `gio trash`, so they can be restored; their
    `.picasa.ini` entries are kept for that. Only when the trash cannot take a
    file does it offer to delete it permanently, with No as the default.
    `--readonly` refuses to delete.
  * On an album (folder list or folder header): select or hold all, export
    the album, edit its description (Picasa's `[Picasa] description=`), show it
    in the file manager, copy its path, rescan it.
* **Fast thumbnail cache** in SQLite (WAL mode), with JPEG blobs of 320 px on
  the long edge. Writes are batched, and each worker thread has its own read
  connection.
* **Formats**: JPEG, PNG, GIF, WebP, HEIC/HEIF/AVIF, and camera RAW (DNG, PEF,
  CR2/CR3, NEF, ARW, ORF, RW2, RAF and others) via LibRaw.
* **RAW speed**: thumbnails come from the JPEG previews embedded in the raw
  file, found by its own TIFF/MakerNote walker. That costs one 256 KB read and
  no demosaic. The viewer uses the full-size camera preview when the file has
  one (Pentax). Otherwise it does a LibRaw half-size decode. A toggle switches
  to LibRaw rendering for all raws.

* **AI tools** (local, offline, on the GPU with MNN's OpenCL backend; build
  with `make AI=1`):
  * **AI Denoise** (AI tab): NAFNet, or SCUNet with "High quality",
    with a strength slider. Results are cached on disk.
  * **AI Deblur** (AI tab): camera shake and motion blur (NAFNet trained
    on GoPro), with a strength slider. It runs on the full-resolution image,
    about 17 s for 16 MP on a TITAN V, after AI Denoise when both are on. It
    works best on mild to moderate shake.
  * **AI Lens Blur** (AI tab): blur by depth, like a wide aperture.
    Click where the photo should stay sharp; the slider sets how strong the
    blur is. Depth comes from Depth Anything V2 Small (about 50 ms); the blur
    itself is C, 0.2 s for 16 MP, so changing the focus or the amount is quick.
  * **Remove** (AI tab): click a person or a thing (MobileSAM selects it, shown in
    red), then Remove fills it in (LaMa).
  * **Upscale on export**: 2× or 4× with Real-ESRGAN, after the crop, so a
    tight crop can come back at full size.
  * **Smart search**: the toggle next to the search box finds photos by what
    is in them ("fireworks", "rice field") using CLIP embeddings of the
    thumbnails. The Properties panel shows what a photo "looks like".
  * **People**: faces are found (YuNet) and grouped by who they are (SFace)
    in the background. People and unnamed groups are listed at the top of the
    folder tree. Naming a group writes Picasa's own `faces=` and
    `[Contacts2]` entries, and the search box finds people by name.
  * **Scene summaries**: SmolVLM-256M, a small vision-language model,
    describes every photo in one sentence ("A boy is eating with
    chopsticks."), from its thumbnail, in the background. The Properties
    panel shows it as "Scene", and the search box searches it. It is kept in
    the thumbnail DB only, never written to the photo's `caption=`.

## Build

Requirements: FPC 3.2, a built Lazarus tree (gtk2 LCL), gcc, and the -dev
packages for libjpeg-turbo, libpng, giflib, libwebp, libheif and sqlite3.
LibRaw 0.20 runtime (`libraw_r.so.20`) plus the matching headers are in
`third_party/libraw-0.20.2-include`.

    make                               # system Lazarus in /usr/lib/lazarus/default/
    make LAZDIR=/path/to/lazarus/      # or a built Lazarus tree; trailing slash required

Tested with Lazarus 2.2 (Ubuntu 22.04 package) and 4.2.

Run `make pretty` before committing. It formats the C core with astyle,
using mcx/mcxcl's options, and the Pascal sources with JCF
(`tools/jcfsettings.cfg`).

The build produces `./pizzicato`. The C core and its benchmark tool are in
`core/` (`core/pzbench`).

### AI tools

    tools/fetch_mnn.sh       # builds MNN with OpenCL and MNN-LLM into third_party/mnn
                             # (or: ln -s <an MNN already staged> third_party/mnn)
    make AI=1

The models are not in the repository. Each feature downloads its model the
first time it is used (or from **AI Models...** in the top bar). These are
zip bundles of the converted `.mnn` files, 2-280 MB each and 975 MB for all
seven. They are fetched with `curl` from `PZ_MODELS_URL` (the zip's name is
appended, so a NeuroJSON-style `...&file=` prefix works), checked against
the SHA-256 in `src/pzmodels.pas`, and unpacked into the model directory. An
interrupted download resumes.

Making the bundles (maintainers):

    tools/fetch_models.sh    # downloads the upstream ONNX/weights + converts them
                             # (needs `pip install MNN onnx`; see below for SmolVLM)
    tools/package_models.sh  # zips them per feature, prints the table for src/pzmodels.pas

The scene captioner is exported by MNN-LLM's `llmexport.py`, which needs
torch (the CPU build will do) and transformers 4.5x:
`PZ_LLM_PYTHON=/path/to/venv/bin/python tools/fetch_models.sh smolvlm`.
Running it needs an MNN built with MNN-LLM (`fetch_mnn.sh`'s default,
`MNN_LLM=1`). Without MNN-LLM, every other AI tool still works.

The models go to `~/.local/share/pizzicato/models` (`PZ_MODELS` overrides).
GPU auto-tuning caches go next to the thumbnail DB. `PZ_AI_GPU=1` or
`PZ_AI_GPU=1:0` (platform:device) picks a GPU, and `PZ_AI_DEVICE=cpu` forces
the CPU. Plain `make` builds without MNN, and the AI tools then say so.

All the models have GPL-compatible licences: NAFNet (MIT, denoise and deblur), SCUNet
(Apache-2.0), Real-ESRGAN (BSD-3), MobileSAM (Apache-2.0), LaMa (Apache-2.0),
CLIP ViT-B/32 (MIT), Depth Anything V2 Small (Apache-2.0), YuNet (MIT), SFace (Apache-2.0) and SmolVLM-256M
(Apache-2.0).
`tests/ai_parity.py` and `tests/clip_parity.py` check the converted models
against onnxruntime.

## Run

    ./pizzicato ~/Pictures            # add folders as library roots (not saved)
    ./pizzicato photo.dng             # open a single photo in the editor
    PZ_DB=/local/disk/pz.db ./pizzicato   # put the thumbnail cache somewhere local

Without arguments it uses the roots saved via *Add Folder…*, or `~/Pictures`.
The cache defaults to `$XDG_CACHE_HOME/pizzicato/library.db`. Keep it on a
local disk, because SQLite WAL on NFS is slow and unsafe.

    ./pizzicato --autoface off --autoscene off   # no face finding / scene summaries in the background

By default (`on`), faces are found and photos described in the background as
soon as their models are installed. With `off`, nothing runs until you ask.
Right-click photos for **Find Faces** and **Describe Scene**. Right-click an
album for the same over the album or **All Photos**. **Stop Finding Faces /
Describing** cancels a run. The results made so far are still loaded, so People,
the "Scene" row in Properties, and search keep working. The models are put on
the GPU only once there is work.

### Keys

| Where   | Key                         | Action                         |
|---------|-----------------------------|--------------------------------|
| Library | arrows, PgUp/PgDn, Home/End | move / scroll                  |
| Library | Enter, double-click         | open in editor                 |
| Library | Ctrl+wheel                  | thumbnail size                 |
| Library | Ctrl+click, Shift+click     | add to / extend the selection  |
| Library | Ctrl+A                      | select the folder              |
| Both    | Ctrl+T                      | tag the photos in the tray     |
| Both    | Ctrl+8                      | star / unstar the tray         |
| Both    | Ctrl+] / Ctrl+[             | rotate clockwise / counter-clockwise |
| Editor  | ←/→, PgUp/PgDn, Space       | previous / next photo          |
| Editor  | Ctrl+Z / Ctrl+Y             | undo / redo                    |
| Editor  | mouse wheel                 | previous / next photo          |
| Editor  | double-click the photo      | 1:1 at that point              |
| Editor  | in 1:1: drag / click        | move the photo / back to fit   |
| Editor  | 1                           | toggle 1:1 at the centre       |
| Editor  | Esc                         | leave 1:1 or crop, else back to library |

## Picasa compatibility

- **Running Picasa at the same time is safe.** When Picasa rewrites a
  `.picasa.ini` that Pizzicato has loaded, Pizzicato re-reads it when saving
  and applies only its own changes on top. On the same key of the same
  photo, Pizzicato's newer edit wins. Opening a photo in the editor also
  picks up what Picasa changed.
- **Folders without a `.picasa.ini`** get Pizzicato's edits in `.pizzi.ini`,
  in the same format. If Picasa later creates a `.picasa.ini` there, the
  first save merges in the `.pizzi.ini` entries it lacks (Picasa's own values
  win) and renames the `.pizzi.ini` to `.pizzi.ini.bak`.
- **Files are written atomically**, with only the changed keys rewritten.
  Unknown sections and keys are kept, and so are the line endings (CRLF or LF).

| `.picasa.ini` key / filter | Status |
|---|---|
| `star=yes`, `rotate=rotate(n)`, `keywords=` (tags), `caption=`, `[Picasa] description=` | read + write |
| `filters=` chain, `redo=` (undo stack) | read + write, unknown entries kept verbatim |
| `fill`, `finetune2` (fill, highlights, shadows, neutral colour, temperature) | rendered |
| `autolight`, `autocolor`, `enhance` | rendered |
| `crop64`, `tilt` | rendered |
| `sat`, `Boost`, `bw`, `sepia`, `warm`, `unsharp2` | rendered |
| `retouch` | kept, **not rendered** (Picasa stores the retouch data elsewhere) |
| `pzbc` (brightness/contrast), `pzvignette`, `pzsoft` | Pizzicato extensions |
| `pzdenoise`, `pzdeblur`, `pzremove` (masks in the album's `.pizzicato/`), `pzlensblur` | Pizzicato AI extensions |
| `faces=rect64(…),<hash>`, `[Contacts2] <hash>=Name;;` | written when a person is named |

The filter maths approximates Picasa's look and is not a bit-exact clone.
Picasa's implementation is closed, and there were too few original/edited
pairs on disk to calibrate against. The straighten scale (`tilt` ±1 = ±10°)
and the `Boost` and `sat` scales are educated guesses. Their constants are at
the top of `src/pzrender.pas` and in `core/pzcore.c`.

## Layout

    core/pzcore.c      decoders, TIFF/EXIF/MakerNote walker, resampler, filters (OpenMP)
    core/pzbench.c     command-line timing tool for the core
    core/pzai.cpp      AI models on MNN (tiling, CLIP, faces, SAM, LaMa, SmolVLM); C ABI in pzai.h
    core/pzai_stub.c   the same API without MNN (plain `make`); core/pzai_cli = test tool
    src/pzai.pas       AI bindings, the GPU worker thread, denoise/deblur/remove/upscale
    src/pzsearch.pas   smart search: CLIP indexer + in-memory int8 index
    src/pzfaces.pas    People: face indexer, groups, persons
    src/pzcaption.pas  scene summaries: SmolVLM caption indexer
    src/pzcorebind.pas Pascal bindings
    src/pzini.pas      .picasa.ini + filter chain model
    src/pzrender.pas   filter chain -> pixel ops
    src/pzlibrary.pas  folders/photos model, SQLite cache, scanner, worker pool
    src/pzviews.pas    library grid, viewer, filmstrip (custom drawn)
    src/mainform.pas   window, edit panel; src/pzbench.inc = --bench driver
    src/pzicons.pas    toolbar icons, embedded from the generated src/pzicons.inc
    tools/make_icons.py  draws the icons (LED's painted style, pycairo): `make icons`
    data/icons/        the icons' 128 px masters

## Benchmarking

    ./pizzicato --bench --log=bench.txt --db=/local/pz.db <root>   # never writes .picasa.ini
    ./pizzicato --gen-all --log=gen.txt --db=/local/pz.db <root>   # build every thumbnail

Under Xvfb, run a window manager as well (for example `xfwm4 --compositor=off &`).
Without one, GTK keeps polling X for frame extents that never arrive, and the
window takes about 0.8 s longer to appear. On a real desktop this doesn't happen.
    core/pzbench thumb|view|raw|full|filters [-j N] files...
