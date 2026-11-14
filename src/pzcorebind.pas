{ Pascal bindings for the pzcore C library (core/pzcore.h). }
unit pzcorebind;

{$mode objfpc}{$H+}
{$PACKRECORDS C}

interface

uses
  ctypes;

type
  Tpz_image = record
    w, h: cint32;
    px: PLongWord;
  end;
  Ppz_image = ^Tpz_image;

  Tpz_meta = record
    width, height: cint32;
    orientation: cint32;
    is_raw: cint32;
    format: cint32;
    taken: cint64;
    exposure, fnumber, iso, focal: cfloat;
    make: array[0..31] of AnsiChar;
    model: array[0..63] of AnsiChar;
    lens: array[0..63] of AnsiChar;
  end;
  Ppz_meta = ^Tpz_meta;

  Tpz_hist = array[0..3, 0..255] of cuint32;

  { pzmerge.c's pz_lin16: a raw decoded with headroom }
  Tpz_lin16 = record
    w, h: cint32;
    px: PWord;
    gain: cfloat;
  end;
  Ppz_lin16 = ^Tpz_lin16;

const
  PZ_MERGE_MAX = 5;

type
  { pzmerge.c's pz_merge_info }
  Tpz_merge_info = record
    ref, w, h: cint;
    dx, dy: array[0..PZ_MERGE_MAX - 1] of cint;
    ev: array[0..PZ_MERGE_MAX - 1] of cfloat;
    range_ev, gain_ev: cfloat;
    error: array[0..255] of AnsiChar;
  end;
  Ppz_merge_info = ^Tpz_merge_info;

const
  PZ_FMT_UNKNOWN = 0;
  PZ_FMT_JPEG = 1;
  PZ_FMT_PNG = 2;
  PZ_FMT_GIF = 3;
  PZ_FMT_RAW = 4;
  PZ_FMT_TIFF = 5;
  PZ_FMT_WEBP = 6;

  PZ_THUMB = 1;
  PZ_RAW_FULL = 2;
  PZ_NO_PREVIEW = 4;
  PZ_PREVIEW_ONLY = 8;

function pz_load(path: PAnsiChar; maxw, maxh, flags: cint; img: Ppz_image;
  meta: Ppz_meta): cint; cdecl; external;
function pz_probe(path: PAnsiChar; meta: Ppz_meta): cint; cdecl; external;
function pz_format_of(path: PAnsiChar): cint; cdecl; external;
function pz_alloc(img: Ppz_image; w, h: cint): cint; cdecl; external;
procedure pz_free(img: Ppz_image); cdecl; external;
function pz_copy(src, dst: Ppz_image): cint; cdecl; external;
function pz_resize(src: Ppz_image; w, h: cint; dst: Ppz_image): cint; cdecl; external;
function pz_orient(img: Ppz_image; orientation: cint): cint; cdecl; external;
function pz_rotate90(img: Ppz_image; quarter_turns_cw: cint): cint; cdecl; external;
function pz_decode_jpeg_mem(buf: PByte; len: culong; maxw, maxh, fast: cint;
  img: Ppz_image): cint; cdecl; external;
function pz_encode_jpeg_mem(img: Ppz_image; quality: cint; out_: PPByte;
  outlen: pculong): cint; cdecl; external;
procedure pz_free_mem(p: Pointer); cdecl; external;
function pz_save_jpeg(path: PAnsiChar; img: Ppz_image; quality: cint): cint;
  cdecl; external;

procedure pz_histogram(img: Ppz_image; var hist: Tpz_hist); cdecl; external;
procedure pz_tone(img: Ppz_image;
  fill, highlights, shadows, brightness, contrast: cfloat); cdecl; external;
procedure pz_color(img: Ppz_image; temperature: cfloat; neutral_argb: cuint32);
  cdecl; external;
procedure pz_autolight(img: Ppz_image); cdecl; external;
procedure pz_autocolor(img: Ppz_image); cdecl; external;
procedure pz_saturation(img: Ppz_image; factor: cfloat); cdecl; external;
procedure pz_boost(img: Ppz_image; amount: cfloat); cdecl; external;
procedure pz_bw(img: Ppz_image); cdecl; external;
procedure pz_sepia(img: Ppz_image); cdecl; external;
procedure pz_warm(img: Ppz_image); cdecl; external;
procedure pz_sharpen(img: Ppz_image; amount, radius: cfloat); cdecl; external;
procedure pz_softfocus(img: Ppz_image; amount: cfloat); cdecl; external;
procedure pz_hdr(img: Ppz_image; amount: cfloat); cdecl; external;
procedure pz_presence(img: Ppz_image; vib, clar, haze: cfloat); cdecl; external;
function pz_raw_linear(path: PAnsiChar; half: cint; out_: Ppz_lin16): cint;
  cdecl; external;
procedure pz_lin16_free(l: Ppz_lin16); cdecl; external;
function pz_hlr_map(l: Ppz_lin16; amount: cfloat; out_: Ppz_image): cint;
  cdecl; external;
procedure pz_match_tones(src, ref, dst: Ppz_image); cdecl; external;
procedure pz_curve_lut(xs, ys: pcfloat; n: cint; lut: PByte); cdecl; external;
procedure pz_curve(img: Ppz_image; xs, ys: pcfloat; n: cint); cdecl; external;
procedure pz_wb(img: Ppz_image; kelvin, tint, k0, t0: cfloat); cdecl; external;
procedure pz_wb_from_neutral(rgb: cuint32; k0, t0: cfloat; kelvin, tint: pcfloat);
  cdecl; external;
procedure pz_wb_auto(img: Ppz_image; k0, t0: cfloat; kelvin, tint: pcfloat);
  cdecl; external;
function pz_raw_asshot(path: PAnsiChar; kelvin, tint: pcfloat): cint; cdecl; external;

const
  PZ_LENS_DISTORTION = 1;
  PZ_LENS_TCA = 2;
  PZ_LENS_VIGNETTING = 4;

function pz_lens_find(make, model, lens: PAnsiChar; name: PAnsiChar;
  namelen: cint): cint;
  cdecl; external;
function pz_lens_correct(img: Ppz_image; make, model, lens: PAnsiChar;
  focal, aperture: cfloat; what: cint): cint; cdecl; external;
{ merge 2..5 bracketed photos into an HDR DNG and/or a tone-mapped JPEG }
function pz_hdr_merge(paths: PPAnsiChar; n: cint; out_dng, out_jpg: PAnsiChar;
  tone: cfloat; info: Ppz_merge_info): cint; cdecl; external;
procedure pz_vignette(img: Ppz_image; amount: cfloat); cdecl; external;
function pz_lensblur(img: Ppz_image; depth: Ppz_image; fx, fy, amount: cfloat): cint;
  cdecl; external;
function pz_crop(img: Ppz_image; l, t, r, b: cfloat): cint; cdecl; external;
function pz_tilt(img: Ppz_image; degrees: cfloat): cint; cdecl; external;
procedure pz_set_threads(n: cint); cdecl; external;
function pz_version: PAnsiChar; cdecl; external;

{ Helpers }
function pz_save_png_gray(path: PAnsiChar; w, h: cint; px: PByte): cint; cdecl; external;
function pz_sha256_file(path: PAnsiChar; hex: PAnsiChar): cint; cdecl; external;
procedure pz_dot_i8(m: PShortInt; scale: PSingle; n, d: cint; q: PSingle; out_: PSingle);
  cdecl; external;
procedure PzInit(out img: Tpz_image);
function PzMake(const m: Tpz_meta): string;

implementation

uses
  SysUtils;

{$linklib pzai}// before pzcore: it uses pzcore's functions
{$linklib pzcore}
{$linklib jpeg}
{$linklib png16}
{$linklib gif}
{$linklib webp}
{$linklib heif}
{$linklib raw_r}
{$linklib lensfun}
{$linklib z}
{$linklib gomp}
{$linklib stdc++}
{$linklib gcc_s}
{$linklib m}

procedure PzInit(out img: Tpz_image);
begin
  img.w := 0;
  img.h := 0;
  img.px := nil;
end;

function PzMake(const m: Tpz_meta): string;
var
  mk, md: string;
begin
  mk := Trim(StrPas(PAnsiChar(@m.make[0])));
  md := Trim(StrPas(PAnsiChar(@m.model[0])));
  if (mk <> '') and (Pos(LowerCase(mk), LowerCase(md)) = 1) then
    Result := md
  else if mk <> '' then
    Result := mk + ' ' + md
  else
    Result := md;
end;

end.
