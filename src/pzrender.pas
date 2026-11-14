{ Apply a Picasa filter chain to an image. The mapping from Picasa's stored
  parameters to pixel operations is an approximation of Picasa's look. }
unit pzrender;

{$mode objfpc}{$H+}

interface

uses
  SysUtils, pzcorebind, pzini;

const
  { Picasa stores straighten as -1..1; this is the angle at |1| }
  PZ_TILT_MAX_DEG = 10.0;

{ Render chain + rotation in place. Img is replaced by the result. }
procedure RenderChain(var Img: Tpz_image; const Chain: TPzChain;
  Rotate: Integer; SkipGeometry: Boolean = False);
{ only the chain's crops and straightening, in order (an AI upscale goes
  between them and the rest: RenderChain(..., SkipGeometry = True)) }
procedure RenderGeometry(var Img: Tpz_image; const Chain: TPzChain);
{ the crops and straightening as a chain string, for cache keys }
function GeometryKey(const Chain: TPzChain): string;
{ Fraction of the source width/height that survives the crops in a chain,
  so a viewer can request a larger decode for heavily cropped photos. }
function ChainZoomFactor(const Chain: TPzChain): Double;
{ Does the chain change the image geometry (crop/tilt)? }
function ChainHasGeometry(const Chain: TPzChain): Boolean;
function IsKnownFilter(const Name: string): Boolean;
{ names inside a chain step (which must not hold ',' or ';'): as hex }
function HexStr(const S: string): string;
function UnHexStr(const S: string): string;
{ the chain's highlight recovery (pzhlr=1,<amount>;, raws, at decode time) }
function HLROf(const Filters: string; out Amount: Double): Boolean;
{ a tone curve's points "x:y/x:y/..." (0..255), sorted by x; False if fewer
  than two }
function ParseCurve(const S: string; out XS, YS: array of Single;
  out N: Integer): Boolean;

implementation

uses
  Math;

function ParseHex32(const S: string): LongWord;
begin
  Result := StrToIntDef('$' + S, 0);
end;

function HLROf(const Filters: string; out Amount: Double): Boolean;
var
  C: TPzChain;
  i: Integer;
begin
  Amount := 0;
  Result := False;
  if Pos('pzhlr', Filters) = 0 then
    Exit;
  C := ParseChain(Filters);
  for i := 0 to High(C) do
    if C[i].Name = 'pzhlr' then
    begin
      Amount := FArg(C[i], 0, 0.5);
      Exit(Amount > 0);
    end;
end;

function HexStr(const S: string): string;
var
  i: Integer;
begin
  Result := '';
  for i := 1 to Length(S) do
    Result := Result + IntToHex(Ord(S[i]), 2);
end;

function UnHexStr(const S: string): string;
var
  i: Integer;
begin
  Result := '';
  i := 1;
  while i < Length(S) do
  begin
    Result := Result + Chr(StrToIntDef('$' + Copy(S, i, 2), 32));
    Inc(i, 2);
  end;
end;

function ParseCurve(const S: string; out XS, YS: array of Single;
  out N: Integer): Boolean;
var
  Parts: TStringArray;
  i, j, c: Integer;
  x, y: Single;
begin
  N := 0;
  Parts := S.Split(['/']);
  for i := 0 to High(Parts) do
  begin
    c := Pos(':', Parts[i]);
    if (c = 0) or (N > High(XS)) then
      Continue;
    x := StrToFloatDef(Copy(Parts[i], 1, c - 1), -1);
    y := StrToFloatDef(Copy(Parts[i], c + 1, MaxInt), -1);
    if (x < 0) or (x > 255) or (y < 0) or (y > 255) then
      Continue;
    { insert in x order; a point at an x already there replaces it }
    j := N;
    while (j > 0) and (XS[j - 1] > x) do
    begin
      XS[j] := XS[j - 1];
      YS[j] := YS[j - 1];
      Dec(j);
    end;
    if (j > 0) and (XS[j - 1] = x) then
    begin
      YS[j - 1] := y;
      for c := j to N - 1 do
      begin
        XS[c] := XS[c + 1];
        YS[c] := YS[c + 1];
      end;
      Continue;
    end;
    XS[j] := x;
    YS[j] := y;
    Inc(N);
  end;
  Result := N >= 2;
end;

procedure ApplyCurve(var Img: Tpz_image; const F: TPzFilter);
var
  XS, YS: array[0..63] of Single;
  N: Integer;
begin
  if (Length(F.Args) > 0) and ParseCurve(F.Args[0], XS, YS, N) then
    pz_curve(@Img, @XS[0], @YS[0], N);
end;

{ pzlens=1,<what>,<focal>,<f-number>,<make>,<model>,<lens> (names in hex):
  lens corrections from lensfun, before any crop or straightening }
procedure ApplyLens(var Img: Tpz_image; const F: TPzFilter);
begin
  if Length(F.Args) >= 6 then
    pz_lens_correct(@Img, PAnsiChar(UnHexStr(F.Args[3])), PAnsiChar(UnHexStr(F.Args[4])),
      PAnsiChar(UnHexStr(F.Args[5])), FArg(F, 1), FArg(F, 2), Round(FArg(F, 0, 7)));
end;

procedure RenderGeometry(var Img: Tpz_image; const Chain: TPzChain);
var
  i: Integer;
  L, T, R, B: Double;
begin
  if Img.px = nil then
    Exit;
  for i := 0 to High(Chain) do
    if Chain[i].Name = 'pzlens' then
      ApplyLens(Img, Chain[i]);
  for i := 0 to High(Chain) do
    if Chain[i].Name = 'tilt' then
      pz_tilt(@Img, FArg(Chain[i], 0) * PZ_TILT_MAX_DEG)
    else if (Chain[i].Name = 'crop64') and (Length(Chain[i].Args) > 0) and
      Crop64Decode(Chain[i].Args[0], L, T, R, B) then
      pz_crop(@Img, L, T, R, B);
end;

function GeometryKey(const Chain: TPzChain): string;
var
  i: Integer;
  G: TPzChain;
begin
  G := nil;
  for i := 0 to High(Chain) do
    if (Chain[i].Name = 'tilt') or (Chain[i].Name = 'crop64') or
      (Chain[i].Name = 'pzlens') then
    begin
      SetLength(G, Length(G) + 1);
      G[High(G)] := Chain[i];
    end;
  Result := ChainToString(G);
end;

procedure RenderChain(var Img: Tpz_image; const Chain: TPzChain;
  Rotate: Integer; SkipGeometry: Boolean);
var
  i: Integer;
  F: TPzFilter;
  N: string;
  L, T, R, B: Double;
  Rad: Single;
begin
  if Img.px = nil then
    Exit;
  for i := 0 to High(Chain) do
  begin
    F := Chain[i];
    N := F.Name;
    { sharpening radius tracks image size so previews look like the export }
    Rad := Max(1.0, Max(Img.w, Img.h) / 1600.0);
    if N = 'fill' then
      pz_tone(@Img, FArg(F, 0), 0, 0, 0, 0)
    else if N = 'finetune2' then
    begin
      pz_tone(@Img, FArg(F, 0), FArg(F, 1), FArg(F, 2), 0, 0);
      if (Length(F.Args) > 4) then
        pz_color(@Img, FArg(F, 4), ParseHex32(F.Args[3]))
      else if Length(F.Args) > 3 then
        pz_color(@Img, 0, ParseHex32(F.Args[3]));
    end
    else if N = 'autolight' then
      pz_autolight(@Img)
    else if N = 'autocolor' then
      pz_autocolor(@Img)
    else if N = 'enhance' then
    begin
      pz_autolight(@Img);
      pz_autocolor(@Img);
    end
    else if N = 'sat' then
      pz_saturation(@Img, 1.0 + FArg(F, 0, 0.5) * 1.5)
    else if N = 'Boost' then
      pz_boost(@Img, Min(1.0, FArg(F, 0, 6) / 12.0))
    else if N = 'bw' then
      pz_bw(@Img)
    else if N = 'sepia' then
      pz_sepia(@Img)
    else if N = 'warm' then
      pz_warm(@Img)
    else if N = 'unsharp2' then
      pz_sharpen(@Img, FArg(F, 0, 0.5) * 1.6, Rad)
    else if (N = 'tilt') and not SkipGeometry then
      pz_tilt(@Img, FArg(F, 0) * PZ_TILT_MAX_DEG)
    else if (N = 'crop64') and not SkipGeometry then
    begin
      if (Length(F.Args) > 0) and Crop64Decode(F.Args[0], L, T, R, B) then
        pz_crop(@Img, L, T, R, B);
    end
    { Pizzicato extensions (Picasa ignores unknown filters) }
    else if N = 'pzbc' then
      pz_tone(@Img, 0, 0, 0, FArg(F, 0), FArg(F, 1))
    else if N = 'pzvignette' then
      pz_vignette(@Img, FArg(F, 0, 0.5))
    else if N = 'pzsoft' then
      pz_softfocus(@Img, FArg(F, 0, 0.5))
    else if N = 'pzhdr' then
      pz_hdr(@Img, FArg(F, 0, 0.5))
    { a tone curve: pzcurve=1,<x:y/x:y/...> }
    else if N = 'pzcurve' then
      ApplyCurve(Img, F)
    { vibrance, clarity, dehaze: pzpres=1,<vib>,<clarity>,<dehaze> }
    else if N = 'pzpres' then
      pz_presence(@Img, FArg(F, 0), FArg(F, 1), FArg(F, 2))
    { white balance: pzwb=1,<mode>,<K>,<tint>,<as-shot K>,<as-shot tint> }
    else if (N = 'pzlens') and not SkipGeometry then
      ApplyLens(Img, F)
    else if N = 'pzwb' then
      pz_wb(@Img, FArg(F, 1, 6500), FArg(F, 2, 0), FArg(F, 3, 6500), FArg(F, 4, 0));
    { pzdenoise, pzdeblur, pzremove and pzlensblur (AI) are applied by their
      callers before the chain, pzsr (AI upscale) between its geometry and
      the rest; retouch and unknown filters are kept but not rendered }
  end;
  if Rotate <> 0 then
    pz_rotate90(@Img, Rotate);
end;

function ChainZoomFactor(const Chain: TPzChain): Double;
var
  i: Integer;
  L, T, R, B: Double;
begin
  Result := 1.0;
  for i := 0 to High(Chain) do
    if (Chain[i].Name = 'crop64') and (Length(Chain[i].Args) > 0) and
      Crop64Decode(Chain[i].Args[0], L, T, R, B) then
      Result := Result * Max(R - L, B - T);
  if Result < 0.05 then
    Result := 0.05;
end;

function ChainHasGeometry(const Chain: TPzChain): Boolean;
var
  i: Integer;
begin
  for i := 0 to High(Chain) do
    if (Chain[i].Name = 'crop64') or (Chain[i].Name = 'tilt') then
      Exit(True);
  Result := False;
end;

function IsKnownFilter(const Name: string): Boolean;
begin
  case Name of
    'fill', 'finetune2', 'autolight', 'autocolor', 'enhance', 'sat', 'Boost', 'bw',
    'sepia', 'warm', 'unsharp2', 'tilt', 'crop64', 'pzbc', 'pzvignette',
    'pzsoft', 'pzhdr', 'pzwb', 'pzlens', 'pzpres', 'pzcurve', 'pzhlr',
    'pzdenoise', 'pzdeblur', 'pzlensblur', 'pzsr':
      Result := True;
    else
      Result := False;
  end;
end;

end.
