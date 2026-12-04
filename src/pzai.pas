{ AI image operations (core/pzai.h on MNN/OpenCL): the model files, a
  synchronous runner for background threads, and the GPU worker thread the
  editor queues its jobs on. Without `make AI=1` PzAIAvailable is False and
  everything here reports so. }
unit pzai;

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, SyncObjs, ctypes, pzcorebind, pzini;

const
  PZ_AI_CPU = 0;
  PZ_AI_OPENCL = 1;
  PZ_AI_VULKAN = 2;

type
  Ppz_ai = Pointer;
  Tpz_ai_progress = function(user: Pointer; done, total: cint): cint; cdecl;

function pz_ai_available: cint; cdecl; external;
function pz_ai_error: PAnsiChar; cdecl; external;
{ what the long job on this thread is doing, for its progress callback }
function pz_ai_stage: PAnsiChar; cdecl; external;
procedure pz_ai_set_cache_dir(dir: PAnsiChar); cdecl; external;
function pz_ai_open(model: PAnsiChar; device, tile, threads: cint; h: PPointer): cint;
  cdecl; external;
procedure pz_ai_close(h: Ppz_ai); cdecl; external;
function pz_ai_backend(h: Ppz_ai): PAnsiChar; cdecl; external;
function pz_ai_tile(h: Ppz_ai): cint; cdecl; external;
function pz_ai_scale(h: Ppz_ai): cint; cdecl; external;
function pz_ai_run_tiled(h: Ppz_ai; img, out_: Ppz_image;
  overlap, rx, ry, rw, rh: cint; cb: Tpz_ai_progress; user: Pointer): cint;
  cdecl; external;
{ 3-D from photos (AnySplat): n photos -> 3-D Gaussians (.ply) and a mesh
  (JMesh .bmsh / .jmsh); nil skips an output; trellis (nil: none) the folder
  of TRELLIS's models, which then fill in the hidden sides (core/pzai.h) }
function pz_ai_splat_make(backbone, heads: PAnsiChar; device: cint;
  photos: Ppz_image; n: cint; ply, mesh, volume: PAnsiChar; res, smooth: cint;
  trellis: PAnsiChar; trellis_surface: cint; cb: Tpz_ai_progress;
  user: Pointer; info: PAnsiChar; infolen: cint): cint; cdecl; external;

const
  { the 3-D bundle's models, in PzAIModelDir }
  SPLAT_BACKBONE_FILE = 'anysplat_backbone.mnn';
  SPLAT_HEADS_FILE = 'anysplat_heads.mnn';
  SPLAT_MAX_PHOTOS = 32;
  { TRELLIS's stage 1 (the coarse shape), in PzAIModelDir }
  TRELLIS_FILES: array[0..3] of string = ('trellis_dino.mnn', 'trellis_flow.mnn',
    'trellis_ssenc.mnn', 'trellis_ssdec.mnn');

{ TRELLIS's models are in PzAIModelDir }
function PzTrellisReady: Boolean;

type
  TPzBoolArray = array of Boolean;

  { the photos a background indexer in manual mode was asked to do
    (--autoface off, --autoscene off); thread-safe }
  TPzWorkList = class
  private
    FLock: TCriticalSection;
    FIds: array of Int64;
    FN: Integer;
    FAll, FCancel: Boolean;
  public
    constructor Create;
    destructor Destroy; override;
    procedure Add(Id: Int64);
    procedure AddAll;
    procedure Cancel;      // drop the requests and stop the run in progress
    { the requests so far, cleared; Want[id] marks a requested photo, All =
      every photo; False when there are none }
    function Take(out Want: TPzBoolArray; out All: Boolean): Boolean;
    function Cancelled: Boolean;
  end;

  TPzAIKind = (akDenoise, akDenoiseHQ, akUpscale, akRemove, akDeblur, akDepth,
    akUpscaleHQ, akFaceRestore);

  TPzAIProgressEvent = procedure(Done, Total: Integer) of object;

const
  PZ_AI_NAMES: array[TPzAIKind] of string =
    ('AI denoise', 'AI denoise (HQ)', 'AI upscale',
    'AI remove', 'AI deblur', 'AI lens blur', 'AI upscale (sharp)', 'AI face restore');

{ built with MNN }
function PzAIAvailable: Boolean;
{ where the .mnn files are: $PZ_MODELS, else ~/.local/share/pizzicato/models }
function PzAIModelDir: string;
function PzAIModelFile(K: TPzAIKind): string;
{ available and the model file is there; Why says what is missing }
function PzAIReady(K: TPzAIKind; out Why: string): Boolean;
{ Run a model over Img in this thread (replaced by the result). Cancel, when
  given, is polled between tiles. Returns 0, 1 cancelled, <0 error. Each
  thread keeps its own model handles open until PzAICloseThread. }
function PzAIRun(K: TPzAIKind; var Img: Tpz_image; Cancel: PInteger = nil;
  Progress: TPzAIProgressEvent = nil): Integer;
procedure PzAICloseThread;
function PzAILastError: string;
{ A job that needs the whole GPU (a 3-D model) holds it: the background
  work (the AI worker, the indexers) closes its models while it is held
  and opens them again after. Nested holds count. }
procedure PzGpuHold(On: Boolean);
function PzGpuHeld: Boolean;
{ Img := Img + Amount * (Other - Img), per channel; same size }
procedure PzMix(var Img: Tpz_image; const Other: Tpz_image; Amount: Double);
{ the chain's AI denoise step (pzdenoise=1,<amount>,<hq>;, always first) }
function DenoiseOf(const Filters: string; out Amount: Double; out K: TPzAIKind): Boolean;
{ the chain's AI deblur step (pzdeblur=1,<amount>;), first or right after
  pzdenoise: camera shake and motion blur, on the denoised image }
function DeblurOf(const Filters: string; out Amount: Double): Boolean;
{ the chain's AI upscale step (pzsr=1,<2|4>;): after the crops and
  straightening, before the other edits }
function UpscaleOf(const Filters: string; out Scale: Integer): Boolean;
{ ... and its detail: 1 = sharp (Real-ESRGAN x4plus), 0 = fast (general-x4v3) }
function UpscaleHQOf(const Filters: string): Boolean;
{ the chain's AI face restore step (pzface=1,<strength>;): after the
  upscale, before the other edits }
function FaceRestoreOf(const Filters: string; out Strength: Double): Boolean;
{ restore the faces of Img in this thread (GFPGAN); Faces gets how many.
  Returns 0, <0 error. }
function PzAIFaceRestore(var Img: Tpz_image; out Faces: Integer): Integer;
{ the chain's AI lens blur step (pzlensblur=1,<x>,<y>,<amount>;), after the
  other AI steps: focus at x, y (0..1 of the upright camera image) }
function LensBlurOf(const Filters: string; out X, Y, Amount: Double): Boolean;
{ Img := its depth map (Depth Anything V2, gray, 255 = nearest, at most
  1024 px), in this thread. Returns 0, <0 error. }
function PzAIDepth(var Img: Tpz_image): Integer;
{ AI upscale by 2 or 4 in this thread (Real-ESRGAN is x4; x2 resamples its
  result down). Outputs are capped at MaxMP megapixels: a larger request is
  scaled down first. Returns 0, 1 cancelled, <0 error. }
function PzUpscale(var Img: Tpz_image; Scale: Integer; Cancel: PInteger = nil;
  MaxMP: Double = 250; HQ: Boolean = False): Integer;
{ apply a chain's AI steps to a full image in this thread (export);
  PhotoPath finds the removal masks }
procedure PzAIApplyChain(var Img: Tpz_image; const Filters, PhotoPath: string;
  Cancel: PInteger);
{ removal masks: <album>/.pizzicato/<photo>.<k>.png, in the upright
  camera image's frame, any size }
function PzMaskPath(const PhotoPath: string; K: Integer): string;
{ the chain's pzremove steps' mask numbers, in order }
function RemoveSteps(const Filters: string): TStringArray;
{ remove the masked area of Img in this thread (LaMa) }
function PzAIInpaint(var Img: Tpz_image; const MaskFile: string): Integer;

type
  { MobileSAM in the main thread: one image's embedding, then masks }
  TPzSam = class
  private
    FEnc, FDec: Ppz_ai;
    FEmb: array of Single;
    FW, FH: Integer;
    FKey: string;
    FError: string;
  public
    destructor Destroy; override;
    { compute the embedding of Img unless Key is the one already there }
    function Embed(const Key: string; const Img: Tpz_image): Boolean;
    { points: x, y pairs in Img pixels; labels 1 = subject, 0 = keep }
    function Mask(const Pts: array of Single; const Labels: array of Integer;
      out M: TBytes): Boolean;
    property W: Integer read FW;
    property H: Integer read FH;
    property Error: string read FError;
  end;

type
  TPzAIJob = class
  public
    Kind: TPzAIKind;
    Key: string;        // what the result is of: photo, its version, model, size
    CachePath: string;  // on-disk copy of the result ('' = none)
    Tag: Pointer;       // the photo
    Img: Tpz_image;     // input; the result when OK
    MaskFile: string;   // akRemove: the mask
    Faces: Integer;     // akFaceRestore: how many were restored
    OK: Boolean;
    Cancel: Integer;    // set to 1 to stop it between tiles
    Error: string;
    Seconds: Double;
    FromCache: Boolean;
    destructor Destroy; override;
  end;

  TPzAIJobEvent = procedure(J: TPzAIJob) of object;
  TPzAIProgressInfo = procedure(Tag: Pointer; Done, Total: Integer) of object;

  { one thread, so one GPU queue; newest job first }
  TPzAIWorker = class(TThread)
  private
    FLock: TCriticalSection;
    FEvent: TEvent;
    FQueue: TList;
    FCurrent: TPzAIJob;
    FDone: TList;
    FOnDone: TPzAIJobEvent;
    FOnProgress: TPzAIProgressInfo;
    FProgTag: Pointer;
    FProgDone, FProgTotal: Integer;
    procedure Deliver;
    procedure DeliverProgress;
    procedure JobProgress(Done, Total: Integer);
  protected
    procedure Execute; override;
  public
    constructor Create;
    destructor Destroy; override;
    procedure Submit(J: TPzAIJob);
    { is a job with this key queued or running? }
    function Pending(const Key: string): Boolean;
    { cancel the queued and running jobs whose Tag is not Keep }
    procedure CancelOthers(Keep: Pointer);
    procedure Stop;
    property OnDone: TPzAIJobEvent read FOnDone write FOnDone;
    property OnProgress: TPzAIProgressInfo read FOnProgress write FOnProgress;
    property ProgressDone: Integer read FProgDone;
    property ProgressTotal: Integer read FProgTotal;
  end;

implementation

uses
  Math, pzlibrary;

const
  MODEL_FILES: array[TPzAIKind] of string = ('nafnet_sidd.mnn', 'scunet_real.mnn',
    'esrgan_x4v3.mnn', 'lama.mnn', 'nafnet_gopro_w32.mnn', 'depth_anything_v2s.mnn',
    'esrgan_x4plus.mnn', 'gfpgan_v14.mnn');
  { face restore also needs the People detector }
  FACE_DET_FILE = 'face_yunet.mnn';
  { overlap between tiles, in input pixels }
  MODEL_OVERLAP: array[TPzAIKind] of Integer = (32, 32, 8, 0, 64, 0, 8, 0);
  { 0: the model's own size; the deblur model is exported at 512 px (at 256
    it has too little context for a large shake and makes ghost edges) }
  MODEL_TILE: array[TPzAIKind] of Integer = (0, 256, 0, -1, 0, -1, 0, -1);

{ TPzWorkList }

constructor TPzWorkList.Create;
begin
  FLock := TCriticalSection.Create;
end;

destructor TPzWorkList.Destroy;
begin
  FLock.Free;
  inherited Destroy;
end;

procedure TPzWorkList.Add(Id: Int64);
begin
  FLock.Enter;
  try
    if FN >= Length(FIds) then
      SetLength(FIds, Max(256, FN * 2));
    FIds[FN] := Id;
    Inc(FN);
    FCancel := False;
  finally
    FLock.Leave;
  end;
end;

procedure TPzWorkList.AddAll;
begin
  FLock.Enter;
  FAll := True;
  FCancel := False;
  FLock.Leave;
end;

procedure TPzWorkList.Cancel;
begin
  FLock.Enter;
  FN := 0;
  FAll := False;
  FCancel := True;
  FLock.Leave;
end;

function TPzWorkList.Cancelled: Boolean;
begin
  Result := FCancel;
end;

function TPzWorkList.Take(out Want: TPzBoolArray; out All: Boolean): Boolean;
var
  i: Integer;
  M: Int64;
begin
  Want := nil;
  FLock.Enter;
  try
    All := FAll;
    Result := FAll or (FN > 0);
    if not FAll and (FN > 0) then
    begin
      M := 0;
      for i := 0 to FN - 1 do
        M := Max(M, FIds[i]);
      SetLength(Want, M + 1);
      for i := 0 to FN - 1 do
        if FIds[i] >= 0 then
          Want[FIds[i]] := True;
    end;
    FN := 0;
    FAll := False;
    FCancel := False;
  finally
    FLock.Leave;
  end;
end;

threadvar
  THandles: array[TPzAIKind] of Ppz_ai;
  TFaceDet: Ppz_ai;  // face restore's YuNet
  TLastError: string;

type
  TRunCtx = record
    Cancel: PInteger;
    Progress: TPzAIProgressEvent;
  end;
  PRunCtx = ^TRunCtx;

function PzAIAvailable: Boolean;
begin
  Result := pz_ai_available <> 0;
end;

function PzTrellisReady: Boolean;
var
  f: string;
begin
  Result := True;
  for f in TRELLIS_FILES do
    if not FileExists(PzAIModelDir + '/' + f) then
      Exit(False);
end;

function PzAIModelDir: string;
begin
  Result := GetEnvironmentVariable('PZ_MODELS');
  if Result = '' then
    Result := GetEnvironmentVariable('HOME') + '/.local/share/pizzicato/models';
  Result := ExcludeTrailingPathDelimiter(Result);
end;

function PzAIModelFile(K: TPzAIKind): string;
begin
  Result := PzAIModelDir + '/' + MODEL_FILES[K];
end;

function PzAIReady(K: TPzAIKind; out Why: string): Boolean;
begin
  Why := '';
  if not PzAIAvailable then
    Why := 'This Pizzicato was built without AI support (make AI=1).'
  else if not FileExists(PzAIModelFile(K)) then
    Why := Format('The model %s is not installed in %s.' + LineEnding +
      'Download it with AI Models... (top bar).', [MODEL_FILES[K], PzAIModelDir])
  else if (K = akFaceRestore) and not FileExists(PzAIModelDir + '/' + FACE_DET_FILE) then
    Why := Format('The model %s is not installed in %s.' + LineEnding +
      'Download it with AI Models... (top bar).', [FACE_DET_FILE, PzAIModelDir]);
  Result := Why = '';
end;

var
  GpuHold: LongInt = 0;

procedure PzGpuHold(On: Boolean);
begin
  if On then
    InterLockedIncrement(GpuHold)
  else if InterLockedDecrement(GpuHold) < 0 then
    InterLockedExchange(GpuHold, 0);
end;

function PzGpuHeld: Boolean;
begin
  Result := GpuHold > 0;
end;

function PzAILastError: string;
begin
  Result := TLastError;
end;

function RunProgress(user: Pointer; done, total: cint): cint; cdecl;
var
  C: PRunCtx;
begin
  C := PRunCtx(user);
  if Assigned(C^.Progress) then
    C^.Progress(done, total);
  if (C^.Cancel <> nil) and (C^.Cancel^ <> 0) then
    Result := 1
  else
    Result := 0;
end;

function PzAIRun(K: TPzAIKind; var Img: Tpz_image; Cancel: PInteger;
  Progress: TPzAIProgressEvent): Integer;
var
  H: Ppz_ai;
  Dev: Integer;
  Why: string;
  Outp: Tpz_image;
  Ctx: TRunCtx;
begin
  TLastError := '';
  if not PzAIReady(K, Why) then
  begin
    TLastError := Why;
    Exit(-1);
  end;
  H := THandles[K];
  if H = nil then
  begin
    if GetEnvironmentVariable('PZ_AI_DEVICE') = 'cpu' then
      Dev := PZ_AI_CPU
    else
      Dev := PZ_AI_OPENCL;
    if pz_ai_open(PAnsiChar(PzAIModelFile(K)), Dev, MODEL_TILE[K], 0, @H) <> 0 then
    begin
      TLastError := StrPas(pz_ai_error);
      Exit(-1);
    end;
    THandles[K] := H;
  end;
  PzInit(Outp);
  Ctx.Cancel := Cancel;
  Ctx.Progress := Progress;
  Result := pz_ai_run_tiled(H, @Img, @Outp, MODEL_OVERLAP[K], 0, 0,
    0, 0, @RunProgress, @Ctx);
  if Result = 0 then
  begin
    pz_free(@Img);
    Img := Outp;
  end
  else
  begin
    if Result < 0 then
      TLastError := StrPas(pz_ai_error);
    pz_free(@Outp);
  end;
end;

procedure PzAICloseThread;
var
  K: TPzAIKind;
begin
  for K := Low(TPzAIKind) to High(TPzAIKind) do
    if THandles[K] <> nil then
    begin
      pz_ai_close(THandles[K]);
      THandles[K] := nil;
    end;
  if TFaceDet <> nil then
  begin
    pz_ai_close(TFaceDet);
    TFaceDet := nil;
  end;
end;

procedure PzMix(var Img: Tpz_image; const Other: Tpz_image; Amount: Double);
var
  i, n, a, c, sh: Integer;
  p, q: LongWord;
  r: LongWord;
begin
  if (Img.px = nil) or (Other.px = nil) or (Img.w <> Other.w) or (Img.h <> Other.h) then
    Exit;
  a := Round(EnsureRange(Amount, 0, 1) * 256);
  n := Img.w * Img.h;
  if a >= 256 then
  begin
    Move(Other.px^, Img.px^, n * 4);
    Exit;
  end;
  for i := 0 to n - 1 do
  begin
    p := Img.px[i];
    q := Other.px[i];
    r := p and $FF000000;
    for c := 0 to 2 do
    begin
      sh := c * 8;
      r := r or (LongWord((Integer((p shr sh) and 255) * (256 - a) +
        Integer((q shr sh) and 255) * a + 128) shr 8) shl sh);
    end;
    Img.px[i] := r;
  end;
end;

function DenoiseOf(const Filters: string; out Amount: Double; out K: TPzAIKind): Boolean;
var
  C: TPzChain;
begin
  Amount := 0;
  K := akDenoise;
  Result := Pos('pzdenoise', Filters) > 0;
  if not Result then
    Exit;
  C := ParseChain(Filters);
  Result := (Length(C) > 0) and (C[0].Name = 'pzdenoise');
  if Result then
  begin
    Amount := FArg(C[0], 0, 0.8);
    if FArg(C[0], 1, 0) >= 0.5 then
      K := akDenoiseHQ;
  end;
end;

function DeblurOf(const Filters: string; out Amount: Double): Boolean;
var
  C: TPzChain;
  i: Integer;
begin
  Amount := 0;
  Result := False;
  if Pos('pzdeblur', Filters) = 0 then
    Exit;
  C := ParseChain(Filters);
  i := 0;
  if (Length(C) > 0) and (C[0].Name = 'pzdenoise') then
    i := 1;
  Result := (i < Length(C)) and (C[i].Name = 'pzdeblur');
  if Result then
    Amount := FArg(C[i], 0, 1);
end;

function UpscaleOf(const Filters: string; out Scale: Integer): Boolean;
var
  C: TPzChain;
  i: Integer;
begin
  Scale := 1;
  Result := False;
  if Pos('pzsr', Filters) = 0 then
    Exit;
  C := ParseChain(Filters);
  for i := 0 to High(C) do
    if C[i].Name = 'pzsr' then
    begin
      Scale := IfThen(Round(FArg(C[i], 0, 4)) <= 2, 2, 4);
      Exit(True);
    end;
end;

function UpscaleHQOf(const Filters: string): Boolean;
var
  C: TPzChain;
  i: Integer;
begin
  Result := False;
  if Pos('pzsr', Filters) = 0 then
    Exit;
  C := ParseChain(Filters);
  for i := 0 to High(C) do
    if C[i].Name = 'pzsr' then
      Exit(Round(FArg(C[i], 1, 0)) = 1);
end;

function FaceRestoreOf(const Filters: string; out Strength: Double): Boolean;
var
  C: TPzChain;
  i: Integer;
begin
  Strength := 0;
  Result := False;
  if Pos('pzface', Filters) = 0 then
    Exit;
  C := ParseChain(Filters);
  for i := 0 to High(C) do
    if C[i].Name = 'pzface' then
    begin
      Strength := FArg(C[i], 0, 0.8);
      Exit(True);
    end;
end;

function LensBlurOf(const Filters: string; out X, Y, Amount: Double): Boolean;
var
  C: TPzChain;
  i: Integer;
begin
  X := 0.5;
  Y := 0.5;
  Amount := 0;
  Result := False;
  if Pos('pzlensblur', Filters) = 0 then
    Exit;
  C := ParseChain(Filters);
  i := 0;
  while (i < Length(C)) and ((C[i].Name = 'pzdenoise') or
      (C[i].Name = 'pzdeblur') or (C[i].Name = 'pzremove')) do
    Inc(i);
  Result := (i < Length(C)) and (C[i].Name = 'pzlensblur');
  if Result then
  begin
    X := EnsureRange(FArg(C[i], 0, 0.5), 0, 1);
    Y := EnsureRange(FArg(C[i], 1, 0.5), 0, 1);
    Amount := EnsureRange(FArg(C[i], 2, 0.5), 0, 1);
  end;
end;

function PzUpscale(var Img: Tpz_image; Scale: Integer; Cancel: PInteger;
  MaxMP: Double; HQ: Boolean): Integer;
var
  TW, TH: Integer;
  f: Double;
  T: Tpz_image;
begin
  Result := 0;
  if (Scale <= 1) or (Img.px = nil) then
    Exit;
  TW := Img.w * Scale;
  TH := Img.h * Scale;
  { the x4 model's output must fit too: shrink the input when needed }
  f := Sqrt(MaxMP * 1e6 / (Img.w * 4.0 * Img.h * 4.0));
  if f < 1 then
  begin
    PzInit(T);
    if pz_resize(@Img, Max(1, Round(Img.w * f)), Max(1, Round(Img.h * f)), @T) <> 0 then
      Exit(-1);
    pz_free(@Img);
    Img := T;
    if TW * Double(TH) > MaxMP * 1e6 then
    begin
      f := Sqrt(MaxMP * 1e6 / (TW * Double(TH)));
      TW := Round(TW * f);
      TH := Round(TH * f);
    end;
  end;
  if HQ then
    Result := PzAIRun(akUpscaleHQ, Img, Cancel)
  else
    Result := PzAIRun(akUpscale, Img, Cancel);
  if (Result = 0) and ((Img.w <> TW) or (Img.h <> TH)) then
  begin
    PzInit(T);
    if pz_resize(@Img, TW, TH, @T) = 0 then
    begin
      pz_free(@Img);
      Img := T;
    end;
  end;
end;

procedure PzAIApplyChain(var Img: Tpz_image; const Filters, PhotoPath: string;
  Cancel: PInteger);
var
  A, LX, LY: Double;
  K: TPzAIKind;
  D: Tpz_image;
  R: TStringArray;
  i: Integer;
begin
  if DenoiseOf(Filters, A, K) then
  begin
    PzInit(D);
    if pz_copy(@Img, @D) = 0 then
    begin
      if PzAIRun(K, D, Cancel) = 0 then
        PzMix(Img, D, A);
      pz_free(@D);
    end;
  end;
  if DeblurOf(Filters, A) then
  begin
    PzInit(D);
    if pz_copy(@Img, @D) = 0 then
    begin
      if PzAIRun(akDeblur, D, Cancel) = 0 then
        PzMix(Img, D, A);
      pz_free(@D);
    end;
  end;
  R := RemoveSteps(Filters);
  for i := 0 to High(R) do
    PzAIInpaint(Img, PzMaskPath(PhotoPath, StrToIntDef(R[i], 0)));
  if LensBlurOf(Filters, LX, LY, A) then
  begin
    PzInit(D);
    if pz_copy(@Img, @D) = 0 then
    begin
      if PzAIDepth(D) = 0 then
        pz_lensblur(@Img, @D, LX, LY, A);
      pz_free(@D);
    end;
  end;
end;

function PzMaskPath(const PhotoPath: string; K: Integer): string;
begin
  Result := ExtractFilePath(PhotoPath) + '.pizzicato/' +
    ExtractFileName(PhotoPath) + '.' + IntToStr(K) + '.png';
end;

function RemoveSteps(const Filters: string): TStringArray;
var
  C: TPzChain;
  i: Integer;
begin
  Result := nil;
  if Pos('pzremove', Filters) = 0 then
    Exit;
  C := ParseChain(Filters);
  for i := 0 to High(C) do
    if (C[i].Name = 'pzremove') and (Length(C[i].Args) > 0) then
    begin
      SetLength(Result, Length(Result) + 1);
      Result[High(Result)] := C[i].Args[0];
    end;
end;

function pz_ai_sam_encode(enc: Ppz_ai; img: Ppz_image; emb: PSingle): cint;
  cdecl; external;
function pz_ai_sam_mask(dec: Ppz_ai; emb: PSingle; w, h: cint;
  pts: PSingle; labels: PInteger; n: cint; mask: PByte): cint; cdecl; external;
function pz_ai_inpaint(lama: Ppz_ai; img: Ppz_image; mask: PByte): cint; cdecl; external;

const
  SAM_EMB = 256 * 64 * 64;

{ a mask file sampled to W x H bytes (nonzero = remove) }
function LoadMask(const F: string; W, H: Integer; out M: TBytes): Boolean;
var
  Img: Tpz_image;
  Meta: Tpz_meta;
  x, y: Integer;
begin
  Result := False;
  M := nil;
  PzInit(Img);
  if pz_load(PAnsiChar(F), 0, 0, 0, @Img, @Meta) < 0 then
    Exit;
  SetLength(M, W * H);
  for y := 0 to H - 1 do
    for x := 0 to W - 1 do
      if (Img.px[(y * Img.h div H) * Img.w + (x * Img.w div W)] and $FF) > 127 then
        M[y * W + x] := 255
      else
        M[y * W + x] := 0;
  pz_free(@Img);
  Result := True;
end;

function PzAIInpaint(var Img: Tpz_image; const MaskFile: string): Integer;
var
  H: Ppz_ai;
  Why: string;
  M: TBytes;
begin
  TLastError := '';
  if not PzAIReady(akRemove, Why) then
  begin
    TLastError := Why;
    Exit(-1);
  end;
  if not LoadMask(MaskFile, Img.w, Img.h, M) then
  begin
    TLastError := 'cannot read the mask ' + MaskFile;
    Exit(-1);
  end;
  H := THandles[akRemove];
  if H = nil then
  begin
    if pz_ai_open(PAnsiChar(PzAIModelFile(akRemove)), PZ_AI_OPENCL, -1, 0, @H) <> 0 then
    begin
      TLastError := StrPas(pz_ai_error);
      Exit(-1);
    end;
    THandles[akRemove] := H;
  end;
  Result := pz_ai_inpaint(H, @Img, @M[0]);
  if Result <> 0 then
    TLastError := StrPas(pz_ai_error);
end;

function pz_ai_depth(h: Ppz_ai; img: Ppz_image; ow, oh: cint; out_: Ppz_image): cint;
  cdecl; external;
function pz_ai_face_restore(det, gfp: Ppz_ai; img: Ppz_image; nfaces: PInteger): cint;
  cdecl; external;

function PzAIFaceRestore(var Img: Tpz_image; out Faces: Integer): Integer;
var
  Why: string;
  n: cint;
begin
  TLastError := '';
  Faces := 0;
  if not PzAIReady(akFaceRestore, Why) then
  begin
    TLastError := Why;
    Exit(-1);
  end;
  if TFaceDet = nil then
    if pz_ai_open(PAnsiChar(PzAIModelDir + '/' + FACE_DET_FILE),
      PZ_AI_OPENCL, -1, 0, @TFaceDet) <> 0 then
    begin
      TLastError := StrPas(pz_ai_error);
      Exit(-1);
    end;
  if THandles[akFaceRestore] = nil then
    if pz_ai_open(PAnsiChar(PzAIModelFile(akFaceRestore)), PZ_AI_OPENCL,
      -1, 0, @THandles[akFaceRestore]) <> 0 then
    begin
      TLastError := StrPas(pz_ai_error);
      Exit(-1);
    end;
  n := 0;
  Result := pz_ai_face_restore(TFaceDet, THandles[akFaceRestore], @Img, @n);
  Faces := n;
  if Result <> 0 then
    TLastError := StrPas(pz_ai_error);
end;

function PzAIDepth(var Img: Tpz_image): Integer;
var
  H: Ppz_ai;
  Why: string;
  D: Tpz_image;
  f: Double;
begin
  TLastError := '';
  if not PzAIReady(akDepth, Why) then
  begin
    TLastError := Why;
    Exit(-1);
  end;
  H := THandles[akDepth];
  if H = nil then
  begin
    if pz_ai_open(PAnsiChar(PzAIModelFile(akDepth)), PZ_AI_OPENCL, -1, 0, @H) <> 0 then
    begin
      TLastError := StrPas(pz_ai_error);
      Exit(-1);
    end;
    THandles[akDepth] := H;
  end;
  { the model sees 518 px: a 1024 px map is plenty for the blur }
  f := Min(1.0, 1024 / Max(Img.w, Img.h));
  PzInit(D);
  Result := pz_ai_depth(H, @Img, Max(1, Round(Img.w * f)), Max(1, Round(Img.h * f)), @D);
  if Result <> 0 then
  begin
    TLastError := StrPas(pz_ai_error);
    Exit;
  end;
  pz_free(@Img);
  Img := D;
end;

{ TPzSam }

destructor TPzSam.Destroy;
begin
  if FEnc <> nil then
    pz_ai_close(FEnc);
  if FDec <> nil then
    pz_ai_close(FDec);
  inherited Destroy;
end;

function TPzSam.Embed(const Key: string; const Img: Tpz_image): Boolean;
var
  Dir: string;
begin
  Result := (Key = FKey) and (FEmb <> nil);
  if Result then
    Exit;
  FError := '';
  Dir := PzAIModelDir + '/';
  if not PzAIAvailable or not FileExists(Dir + 'mobilesam_enc.mnn') or
    not FileExists(Dir + 'mobilesam_dec2.mnn') then
  begin
    FError := 'The subject-selection model (MobileSAM) is not installed in ' +
      PzAIModelDir + '. Run tools/fetch_models.sh mobilesam.';
    Exit;
  end;
  if (FEnc = nil) and (pz_ai_open(PAnsiChar(Dir + 'mobilesam_enc.mnn'),
    PZ_AI_OPENCL, -1, 0, @FEnc) <> 0) then
  begin
    FError := StrPas(pz_ai_error);
    Exit;
  end;
  if (FDec = nil) and (pz_ai_open(PAnsiChar(Dir + 'mobilesam_dec.mnn'),
    PZ_AI_CPU, -1, 0, @FDec) <> 0) then
  begin
    FError := StrPas(pz_ai_error);
    Exit;
  end;
  SetLength(FEmb, SAM_EMB);
  Result := pz_ai_sam_encode(FEnc, @Img, @FEmb[0]) = 0;
  if Result then
  begin
    FKey := Key;
    FW := Img.w;
    FH := Img.h;
  end
  else
  begin
    FError := StrPas(pz_ai_error);
    FEmb := nil;
    FKey := '';
  end;
end;

function TPzSam.Mask(const Pts: array of Single; const Labels: array of Integer;
  out M: TBytes): Boolean;
begin
  M := nil;
  Result := False;
  if (FEmb = nil) or (Length(Labels) = 0) then
    Exit;
  SetLength(M, FW * FH);
  Result := pz_ai_sam_mask(FDec, @FEmb[0], FW, FH, @Pts[0], @Labels[0],
    Length(Labels), @M[0]) = 0;
  if not Result then
    FError := StrPas(pz_ai_error);
end;

{ TPzAIJob }

destructor TPzAIJob.Destroy;
begin
  pz_free(@Img);
  inherited Destroy;
end;

{ TPzAIWorker }

constructor TPzAIWorker.Create;
begin
  FLock := TCriticalSection.Create;
  FEvent := TEvent.Create(nil, False, False, '');
  FQueue := TList.Create;
  FDone := TList.Create;
  FreeOnTerminate := False;
  inherited Create(False);
end;

destructor TPzAIWorker.Destroy;
var
  i: Integer;
begin
  Stop;
  for i := 0 to FQueue.Count - 1 do
    TPzAIJob(FQueue[i]).Free;
  for i := 0 to FDone.Count - 1 do
    TPzAIJob(FDone[i]).Free;
  FQueue.Free;
  FDone.Free;
  FEvent.Free;
  FLock.Free;
  inherited Destroy;
end;

procedure TPzAIWorker.Stop;
begin
  if Finished then
    Exit;
  Terminate;
  FLock.Enter;
  if FCurrent <> nil then
    FCurrent.Cancel := 1;
  FLock.Leave;
  FEvent.SetEvent;
  WaitFor;
end;

procedure TPzAIWorker.Submit(J: TPzAIJob);
begin
  FLock.Enter;
  FQueue.Insert(0, J);
  FLock.Leave;
  FEvent.SetEvent;
end;

function TPzAIWorker.Pending(const Key: string): Boolean;
var
  i: Integer;
begin
  Result := False;
  FLock.Enter;
  try
    if (FCurrent <> nil) and (FCurrent.Key = Key) and (FCurrent.Cancel = 0) then
      Exit(True);
    for i := 0 to FQueue.Count - 1 do
      if TPzAIJob(FQueue[i]).Key = Key then
        Exit(True);
  finally
    FLock.Leave;
  end;
end;

procedure TPzAIWorker.CancelOthers(Keep: Pointer);
var
  i: Integer;
begin
  FLock.Enter;
  try
    for i := FQueue.Count - 1 downto 0 do
      if TPzAIJob(FQueue[i]).Tag <> Keep then
      begin
        TPzAIJob(FQueue[i]).Free;
        FQueue.Delete(i);
      end;
    if (FCurrent <> nil) and (FCurrent.Tag <> Keep) then
      FCurrent.Cancel := 1;
  finally
    FLock.Leave;
  end;
end;

procedure TPzAIWorker.JobProgress(Done, Total: Integer);
begin
  FProgDone := Done;
  FProgTotal := Total;
  { a few updates a second is plenty }
  if (Done = 1) or (Done = Total) or (Done mod Max(1, Total div 20) = 0) then
    Queue(@DeliverProgress);
end;

procedure TPzAIWorker.DeliverProgress;
begin
  if Assigned(FOnProgress) and not Terminated then
    FOnProgress(FProgTag, FProgDone, FProgTotal);
end;

procedure TPzAIWorker.Deliver;
var
  L: TList;
  i: Integer;
begin
  FLock.Enter;
  L := FDone;
  FDone := TList.Create;
  FLock.Leave;
  for i := 0 to L.Count - 1 do
    if Assigned(FOnDone) and not Terminated then
      FOnDone(TPzAIJob(L[i]))
    else
      TPzAIJob(L[i]).Free;
  L.Free;
end;

procedure TPzAIWorker.Execute;
var
  J: TPzAIJob;
  T0: Double;
  Buf: PByte;
  Len: culong;
  Ms: TMemoryStream;
  Done: Tpz_image;
  rc: Integer;
begin
  while not Terminated do
  begin
    { the GPU wanted elsewhere: the models off it until it is back }
    if PzGpuHeld then
    begin
      PzAICloseThread;
      while PzGpuHeld and not Terminated do
        Sleep(100);
      Continue;
    end;
    J := nil;
    FLock.Enter;
    if FQueue.Count > 0 then
    begin
      J := TPzAIJob(FQueue[0]);
      FQueue.Delete(0);
    end;
    FCurrent := J;
    FLock.Leave;
    if J = nil then
    begin
      FEvent.WaitFor(500);
      Continue;
    end;
    T0 := NowSeconds;
    { a result computed before comes from the disk cache }
    if (J.CachePath <> '') and FileExists(J.CachePath) then
    begin
      Ms := TMemoryStream.Create;
      try
        Ms.LoadFromFile(J.CachePath);
        PzInit(Done);
        { an upscale's result is 4x its input }
        if (pz_decode_jpeg_mem(Ms.Memory, Ms.Size, 0, 0, 0, @Done) = 0) and
          (Done.w = J.Img.w * IfThen(J.Kind = akUpscale, 4, 1)) and
          (Done.h = J.Img.h * IfThen(J.Kind = akUpscale, 4, 1)) then
        begin
          pz_free(@J.Img);
          J.Img := Done;
          J.OK := True;
          J.FromCache := True;
        end
        else
          pz_free(@Done);
      except
        J.OK := False;
      end;
      Ms.Free;
    end;
    if not J.OK then
    begin
      FProgTag := J.Tag;
      if J.Kind = akRemove then
        rc := PzAIInpaint(J.Img, J.MaskFile)
      else if J.Kind = akFaceRestore then
        rc := PzAIFaceRestore(J.Img, J.Faces)
      else if J.Kind = akDepth then
        rc := PzAIDepth(J.Img)
      else
        rc := PzAIRun(J.Kind, J.Img, @J.Cancel, @JobProgress);
      J.OK := rc = 0;
      if rc < 0 then
        J.Error := PzAILastError;
      if J.OK and (J.CachePath <> '') then
      begin
        { keep it for next time: JPEG at q97 is quick to write and read back }
        Buf := nil;
        if pz_encode_jpeg_mem(@J.Img, 97, @Buf, @Len) = 0 then
        begin
          ForceDirectories(ExtractFileDir(J.CachePath));
          Ms := TMemoryStream.Create;
          try
            Ms.WriteBuffer(Buf^, Len);
            try
              Ms.SaveToFile(J.CachePath + '.part');
              RenameFile(J.CachePath + '.part', J.CachePath);
            except
              DeleteFile(J.CachePath + '.part');
            end;
          finally
            Ms.Free;
          end;
          pz_free_mem(Buf);
        end;
      end;
    end;
    J.Seconds := NowSeconds - T0;
    FLock.Enter;
    FCurrent := nil;
    FDone.Add(J);
    FLock.Leave;
    Queue(@Deliver);
  end;
  PzAICloseThread;
end;

end.
