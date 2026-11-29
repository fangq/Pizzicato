{ SPDX-License-Identifier: GPL-3.0-or-later
  v2m -- Copyright (C) 2026  Qianqian Fang <q.fang at neu.edu>

  i2mvol -- (Pizzicato) the part of v2m's i2mvol that i2mmesh uses: the
  affine type and its inverse. The image readers are left out. }
unit i2mvol;

{$mode objfpc}{$H+}

interface

type
  TI2MAffine = array[0..15] of Double;   { row-major 4x4, voxel -> world }

function I2MInvert(const A: TI2MAffine; out AInv: TI2MAffine): Boolean;

implementation

function I2MInvert(const A: TI2MAffine; out AInv: TI2MAffine): Boolean;
var
  M: array[0..3, 0..7] of Double;
  r, c, p, k: Integer;
  t, f: Double;
begin
  for r := 0 to 3 do
    for c := 0 to 3 do
    begin
      M[r, c] := A[4 * r + c];
      if r = c then M[r, c + 4] := 1 else M[r, c + 4] := 0;
    end;
  for c := 0 to 3 do
  begin
    p := c;
    for r := c + 1 to 3 do
      if Abs(M[r, c]) > Abs(M[p, c]) then p := r;
    if Abs(M[p, c]) < 1e-12 then Exit(False);
    if p <> c then
      for k := 0 to 7 do
      begin
        t := M[c, k];
        M[c, k] := M[p, k];
        M[p, k] := t;
      end;
    f := M[c, c];
    for k := 0 to 7 do M[c, k] := M[c, k] / f;
    for r := 0 to 3 do
      if r <> c then
      begin
        f := M[r, c];
        if f <> 0 then
          for k := 0 to 7 do M[r, k] := M[r, k] - f * M[c, k];
      end;
  end;
  for r := 0 to 3 do
    for c := 0 to 3 do AInv[4 * r + c] := M[r, c + 4];
  Result := True;
end;

end.
