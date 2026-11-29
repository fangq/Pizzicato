{ The 3-D viewer: a JMesh (.bmsh / .jmsh), .off or .stl surface, lit, with
  the mouse to turn (left), move (right, middle or ctrl + left) and zoom
  (wheel) it.

  Ported from trussnet's v2m (i2mview, same author, GPL-3.0-or-later), whose
  drawing is mcxstudio2's (mcxgl: the camera, the shaders, the buffers): the
  mesh path only -- no image volume, no shapes, no axes -- plus the corners'
  own colours (Pizzicato's 3-D models carry the photos' colours per vertex).
  Where the display has no GL visual (X2Go, NX, VNC) it renders offscreen
  through EGL (i2megl) and copies the picture in. The meshes come through
  v2m's i2mmesh, so v2mesh's tetrahedral meshes and surfaces open too. }
unit pzview3d;

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Math, Controls, ExtCtrls, Forms, Graphics, StdCtrls, Dialogs,
  OpenGLContext, GL, GLext, IntfGraphics, GraphType, mcxgl, i2mmesh, i2megl;

{ show a mesh file in the 3-D viewer window (one window, reused) }
procedure PzShow3D(const AFileName: string);

implementation

type
  { triangles in one buffer: position, normal, rgba per corner (i2mview's
    TI2MBuffer, with a colour per corner) }
  TPzTriBuffer = class
  private
    FData: array of Single;
    FUsed: Integer;
    FVAO, FVBO: GLuint;
    FDirty: Boolean;
  public
    destructor Destroy; override;
    procedure Clear;
    procedure Reserve(AVertices: Integer);
    procedure Tri(const A, B, C, CA, CB, CC: TI2MPoint);
    procedure Draw;
    property Count: Integer read FUsed;
  end;

  TPzView3D = class
  private
    FHost: TWinControl;
    FGL: TOpenGLControl;
    FBox: TPaintBox;
    FSurface: TControl;
    FEgl: Boolean;
    FOffscreen: TMcxTarget;
    FFrameBmp: TBitmap;
    FBackend, FDescription: string;
    FCamera: TMcxCamera;
    FShader: TMcxShader;
    FSurf: TPzTriBuffer;
    FMesh: TI2MMesh;
    FColored: Boolean;
    FLo, FHi: TMcxVec3;
    FShowEdges: Boolean;
    FReady, FFailed, FDragging, FPanning, FPainting, FRefreshQueued: Boolean;
    FDragX, FDragY: Integer;
    FPanX, FPanY: Single;
    FBack: TMcxVec3;
    function Current: Boolean;
    function Start: Boolean;
    procedure AsyncRefresh(Data: PtrInt);
    procedure BoxPaint(Sender: TObject);
    procedure GLPaint(Sender: TObject);
    procedure RenderScene(AWidth, AHeight: Integer);
    procedure MouseDown(Sender: TObject; Button: TMouseButton;
      Shift: TShiftState; X, Y: Integer);
    procedure MouseMove(Sender: TObject; Shift: TShiftState; X, Y: Integer);
    procedure MouseUp(Sender: TObject; Button: TMouseButton;
      Shift: TShiftState; X, Y: Integer);
    procedure MouseWheel(Sender: TObject; Shift: TShiftState;
      WheelDelta: Integer; MousePos: TPoint; var Handled: Boolean);
  public
    constructor Create(AHost: TWinControl);
    destructor Destroy; override;
    { takes the mesh (and frees it later) }
    procedure SetMesh(AMesh: TI2MMesh);
    procedure ResetView;
    procedure Refresh;
    property ShowEdges: Boolean read FShowEdges write FShowEdges;
    property Backend: string read FBackend;
    property Description: string read FDescription;
  end;

  TPzView3DForm = class(TForm)
  private
    FView: TPzView3D;
    FInfo: TLabel;
    FEdges: TCheckBox;
    procedure OpenClick(Sender: TObject);
    procedure ResetClick(Sender: TObject);
    procedure EdgesClick(Sender: TObject);
    procedure FormClose(Sender: TObject; var CloseAction: TCloseAction);
  public
    constructor CreateViewer(AOwner: TComponent);
    destructor Destroy; override;
    function LoadFile(const AFileName: string): Boolean;
  end;

const
  { i2mview's mesh shader; uLit: how much the light shades (a photo's
    colours want little of it) }
  MeshVS =
    '#version 330 core'#10 + 'layout(location = 0) in vec3 aPos;'#10 +
    'layout(location = 1) in vec3 aNormal;'#10 +
    'layout(location = 2) in vec4 aColour;'#10 + 'uniform mat4 uMVP;'#10 +
    'out vec3 vNormal; out vec4 vColour;'#10 +
    'void main() { vNormal = aNormal; vColour = aColour;'#10 +
    '  gl_Position = uMVP * vec4(aPos, 1.0); }'#10;
  MeshFS =
    '#version 330 core'#10 + 'in vec3 vNormal; in vec4 vColour;'#10 +
    'out vec4 oColour;'#10 +
    'uniform vec3 uLight; uniform int uWire; uniform float uLit;'#10 +
    'void main() {'#10 +
    '  if (uWire == 1) { oColour = vec4(vColour.rgb * 0.25, 0.6); return; }'#10 +
    '  float d = abs(dot(normalize(vNormal), normalize(uLight)));'#10 +
    '  oColour = vec4(vColour.rgb * (1.0 - uLit + uLit * d), 1.0); }'#10;

var
  Viewer: TPzView3DForm = nil;

{ ------------------------------------------------------------ the buffer --- }

destructor TPzTriBuffer.Destroy;
begin
  if FVBO <> 0 then glDeleteBuffers(1, @FVBO);
  if FVAO <> 0 then glDeleteVertexArrays(1, @FVAO);
  inherited Destroy;
end;

procedure TPzTriBuffer.Clear;
begin
  FUsed := 0;
  FDirty := True;
end;

procedure TPzTriBuffer.Reserve(AVertices: Integer);
begin
  if (FUsed + AVertices) * 10 > Length(FData) then
    SetLength(FData, Max((FUsed + AVertices) * 10, 2 * Length(FData)));
end;

procedure TPzTriBuffer.Tri(const A, B, C, CA, CB, CC: TI2MPoint);
var
  ux, uy, uz, vx, vy, vz, nx, ny, nz, l: Single;
  k, o: Integer;
  P, Q: array[0..2] of TI2MPoint;
begin
  Reserve(3);
  ux := B.x - A.x;
  uy := B.y - A.y;
  uz := B.z - A.z;
  vx := C.x - A.x;
  vy := C.y - A.y;
  vz := C.z - A.z;
  nx := uy * vz - uz * vy;
  ny := uz * vx - ux * vz;
  nz := ux * vy - uy * vx;
  l := Sqrt(nx * nx + ny * ny + nz * nz);
  if l > 0 then
  begin
    nx := nx / l;
    ny := ny / l;
    nz := nz / l;
  end;
  P[0] := A;
  P[1] := B;
  P[2] := C;
  Q[0] := CA;
  Q[1] := CB;
  Q[2] := CC;
  for k := 0 to 2 do
  begin
    o := FUsed * 10;
    FData[o] := P[k].x;
    FData[o + 1] := P[k].y;
    FData[o + 2] := P[k].z;
    FData[o + 3] := nx;
    FData[o + 4] := ny;
    FData[o + 5] := nz;
    FData[o + 6] := Q[k].x;
    FData[o + 7] := Q[k].y;
    FData[o + 8] := Q[k].z;
    FData[o + 9] := 1;
    Inc(FUsed);
  end;
  FDirty := True;
end;

procedure TPzTriBuffer.Draw;
begin
  if FUsed = 0 then Exit;
  if FVAO = 0 then
  begin
    glGenVertexArrays(1, @FVAO);
    glGenBuffers(1, @FVBO);
  end;
  glBindVertexArray(FVAO);
  if FDirty then
  begin
    glBindBuffer(GL_ARRAY_BUFFER, FVBO);
    glBufferData(GL_ARRAY_BUFFER, FUsed * 10 * SizeOf(Single), @FData[0],
      GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 10 * SizeOf(Single), nil);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 10 * SizeOf(Single),
      Pointer(3 * SizeOf(Single)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, 10 * SizeOf(Single),
      Pointer(6 * SizeOf(Single)));
    glEnableVertexAttribArray(2);
    FDirty := False;
    { (the copy on the GPU is the one drawn from now on) }
    FData := nil;
  end;
  glDrawArrays(GL_TRIANGLES, 0, FUsed);
  glBindVertexArray(0);
end;

{ -------------------------------------------------------------- the view --- }

constructor TPzView3D.Create(AHost: TWinControl);
var
  Desc: string;
  Samples: Integer;
begin
  FHost := AHost;
  FCamera := TMcxCamera.Create;
  FSurf := TPzTriBuffer.Create;
  FBack := McxVec3(0.13, 0.13, 0.14);
  Samples := 4;
  { the LCL's GL control raises inside handle creation when the display has
    no GL visual (X2Go, NX, VNC, ...): look first (i2mview) }
  FEgl := False;
  if not I2MGlxUsable(Samples) then
  begin
    Samples := 1;
    FEgl := not I2MGlxUsable(1);
  end;
  if GetEnvironmentVariable('PZ_GL') = 'egl' then
    FEgl := True;
  if FEgl then
  begin
    FEgl := I2MEglOpen(emAuto, Desc);
    if FEgl then
      FBackend := 'offscreen, ' + Desc
    else
      FBackend := 'no GL window and no EGL (' + Desc + ')';
  end;
  if FEgl or (FBackend <> '') then
  begin
    FBox := TPaintBox.Create(FHost);
    FBox.Parent := FHost;
    FBox.Align := alClient;
    FBox.OnPaint := @BoxPaint;
    FBox.OnMouseDown := @MouseDown;
    FBox.OnMouseMove := @MouseMove;
    FBox.OnMouseUp := @MouseUp;
    FBox.OnMouseWheel := @MouseWheel;
    FSurface := FBox;
    FFrameBmp := TBitmap.Create;
    Exit;
  end;
  FBackend := 'GL window';
  FGL := TOpenGLControl.Create(FHost);
  FGL.Parent := FHost;
  FGL.Align := alClient;
  FGL.DepthBits := 24;
  FGL.MultiSampling := Samples;
  FGL.OpenGLMajorVersion := 3;
  FGL.OpenGLMinorVersion := 3;
  FGL.OnPaint := @GLPaint;
  FGL.OnMouseDown := @MouseDown;
  FGL.OnMouseMove := @MouseMove;
  FGL.OnMouseUp := @MouseUp;
  FGL.OnMouseWheel := @MouseWheel;
  FSurface := FGL;
end;

destructor TPzView3D.Destroy;
begin
  Application.RemoveAsyncCalls(Self);
  if Current then
  begin
    FreeAndNil(FSurf);
    FreeAndNil(FShader);
    FreeAndNil(FOffscreen);
  end;
  if FEgl then
    I2MEglClose;
  FMesh.Free;
  FFrameBmp.Free;
  FCamera.Free;
  inherited Destroy;
end;

function TPzView3D.Current: Boolean;
begin
  if FEgl then
    Result := I2MEglMakeCurrent
  else
    Result := (FGL <> nil) and FGL.MakeCurrent;
end;

function TPzView3D.Start: Boolean;
begin
  Result := FReady;
  if FReady or FFailed then
    Exit;
  if not McxGLLoad then
  begin
    FFailed := True;
    FDescription := 'OpenGL 3.3 is not available: ' + McxGLDescribe;
    Exit(False);
  end;
  FShader := TMcxShader.Create;
  if not FShader.Build(MeshVS, MeshFS) then
  begin
    FDescription := 'surface shader: ' + FShader.Error;
    FFailed := True;
    Exit(False);
  end;
  FDescription := McxGLDescribe;
  FReady := True;
  Result := True;
end;

procedure TPzView3D.Refresh;
begin
  if FPainting then
  begin   { (GTK refuses an invalidation during a paint: after it) }
    if not FRefreshQueued then
    begin
      FRefreshQueued := True;
      Application.QueueAsyncCall(@AsyncRefresh, 0);
    end;
    Exit;
  end;
  if FSurface <> nil then
    FSurface.Invalidate;
end;

procedure TPzView3D.AsyncRefresh(Data: PtrInt);
begin
  FRefreshQueued := False;
  Refresh;
end;

procedure TPzView3D.SetMesh(AMesh: TI2MMesh);
var
  S: TI2MSoup;
  i: Integer;
  r, g, b: Single;
  Col, Big, Neg: TI2MPoint;
  None: array of Boolean;
begin
  FMesh.Free;
  FMesh := AMesh;
  FColored := AMesh.HasColors;
  None := nil;
  { (the whole mesh: a box past it, so nothing is lost to rounding) }
  Big.x := 1e30;
  Big.y := 1e30;
  Big.z := 1e30;
  Neg.x := -1e30;
  Neg.y := -1e30;
  Neg.z := -1e30;
  S := AMesh.CutOut(Neg, Big, None);
  FSurf.Clear;
  FSurf.Reserve(Length(S.P));
  for i := 0 to High(S.Tag) do
    if Length(S.C) = Length(S.P) then
      FSurf.Tri(S.P[3 * i], S.P[3 * i + 1], S.P[3 * i + 2], S.C[3 * i],
        S.C[3 * i + 1], S.C[3 * i + 2])
    else
    begin
      { v2m's label palette's first colours, else a light grey }
      case Abs(S.Tag[i]) mod 6 of
        0: begin
          r := 0.75;
          g := 0.75;
          b := 0.75;
        end;
        1: begin
          r := 0.55;
          g := 0.70;
          b := 0.85;
        end;
        2: begin
          r := 0.95;
          g := 0.65;
          b := 0.40;
        end;
        3: begin
          r := 0.55;
          g := 0.80;
          b := 0.55;
        end;
        4: begin
          r := 0.90;
          g := 0.55;
          b := 0.55;
        end;
        else
        begin
          r := 0.75;
          g := 0.65;
          b := 0.85;
        end;
      end;
      Col.x := r;
      Col.y := g;
      Col.z := b;
      FSurf.Tri(S.P[3 * i], S.P[3 * i + 1], S.P[3 * i + 2], Col, Col, Col);
    end;
  FLo := McxVec3(AMesh.Lo.x, AMesh.Lo.y, AMesh.Lo.z);
  FHi := McxVec3(AMesh.Hi.x, AMesh.Hi.y, AMesh.Hi.z);
  FShowEdges := not FColored and (Length(S.Tag) < 200000);
  ResetView;
end;

procedure TPzView3D.ResetView;
var
  Aspect, Pad: Single;
begin
  if FColored then
  begin
    { a 3-D model from photos: from where the first photo was taken (the
      model's -y side, z up), a little above }
    FCamera.Azimuth := -Pi / 2;
    FCamera.Elevation := 0.12;
  end
  else
  begin   { (i2mview's oblique default) }
    FCamera.Azimuth := Pi / 2 - 0.67;
    FCamera.Elevation := 0.5;
  end;
  Aspect := 1;
  if (FSurface <> nil) and (FSurface.Height > 0) then
    Aspect := FSurface.Width / FSurface.Height;
  Pad := Max(FHi.x - FLo.x, Max(FHi.y - FLo.y, FHi.z - FLo.z)) * 0.02;
  FCamera.FrameBox(McxVec3(FLo.x - Pad, FLo.y - Pad, FLo.z - Pad),
    McxVec3(FHi.x + Pad, FHi.y + Pad, FHi.z + Pad), 45, Aspect);
  FPanX := 0;
  FPanY := 0;
  Refresh;
end;

procedure TPzView3D.RenderScene(AWidth, AHeight: Integer);
var
  MVP: TMcxMat4;
begin
  if AHeight < 1 then
    AHeight := 1;
  glViewport(0, 0, AWidth, AHeight);
  glClearColor(FBack.x, FBack.y, FBack.z, 1);
  glClear(GL_COLOR_BUFFER_BIT or GL_DEPTH_BUFFER_BIT);
  if FSurf.Count = 0 then
    Exit;
  glEnable(GL_DEPTH_TEST);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  MVP := McxMat4Mul(McxMat4Perspective(45, AWidth / AHeight,
    FCamera.Distance * 0.01, FCamera.Distance * 10),
    McxMat4Mul(McxMat4Translate(FPanX, FPanY, 0), FCamera.View));
  FShader.Use;
  FShader.SetMat4('uMVP', MVP);
  FShader.SetVec3('uLight', McxVec3Norm(McxVec3Sub(FCamera.Eye, FCamera.Target)));
  FShader.SetFloat('uLit', IfThen(FColored, 0.3, 0.62));
  FShader.SetInt('uWire', 0);
  glEnable(GL_POLYGON_OFFSET_FILL);
  glPolygonOffset(1, 1);
  FSurf.Draw;
  glDisable(GL_POLYGON_OFFSET_FILL);
  if FShowEdges then
  begin
    FShader.SetInt('uWire', 1);
    glDepthMask(GL_FALSE);
    glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
    FSurf.Draw;
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    glDepthMask(GL_TRUE);
  end;
end;

procedure TPzView3D.GLPaint(Sender: TObject);
begin
  if not FGL.MakeCurrent then
    Exit;
  if not Start then
  begin
    glClearColor(FBack.x, FBack.y, FBack.z, 1);
    glClear(GL_COLOR_BUFFER_BIT or GL_DEPTH_BUFFER_BIT);
    FGL.SwapBuffers;
    Exit;
  end;
  FPainting := True;
  try
    RenderScene(FGL.Width, FGL.Height);
    FGL.SwapBuffers;
  finally
    FPainting := False;
  end;
end;

{ offscreen: render into a framebuffer object, read it back, show it }
procedure TPzView3D.BoxPaint(Sender: TObject);
var
  W, H, y: Integer;
  Img: TLazIntfImage;
  Px: array of Byte;
  Desc: TRawImageDescription;
begin
  W := FBox.Width;
  H := FBox.Height;
  if (W < 1) or (H < 1) then
    Exit;
  FPainting := True;
  try
    if not FEgl or not Current or not Start then
    begin
      FBox.Canvas.Brush.Color :=
        RGBToColor(Round(FBack.x * 255), Round(FBack.y * 255), Round(FBack.z * 255));
      FBox.Canvas.FillRect(0, 0, W, H);
      FBox.Canvas.Font.Color := clWhite;
      FBox.Canvas.TextOut(10, 10, 'no OpenGL: ' + FBackend + ' ' + FDescription);
      Exit;
    end;
    if FOffscreen = nil then
      FOffscreen := TMcxTarget.Create;
    if not FOffscreen.Bind(W, H) then
    begin
      FOffscreen.Unbind;
      Exit;
    end;
    RenderScene(W, H);
    SetLength(Px, W * H * 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, W, H, GL_BGRA, GL_UNSIGNED_BYTE, @Px[0]);
    FOffscreen.Unbind;
    Img := TLazIntfImage.Create(0, 0);
    try
      Desc.Init_BPP32_B8G8R8_BIO_TTB(W, H);
      Img.DataDescription := Desc;
      for y := 0 to H - 1 do   { GL's rows run bottom up }
        Move(Px[(H - 1 - y) * W * 4], Img.GetDataLineStart(y)^, W * 4);
      FFrameBmp.LoadFromIntfImage(Img);
    finally
      Img.Free;
    end;
    FBox.Canvas.Draw(0, 0, FFrameBmp);
  finally
    FPainting := False;
  end;
end;

procedure TPzView3D.MouseDown(Sender: TObject; Button: TMouseButton;
  Shift: TShiftState; X, Y: Integer);
begin
  { left: orbit; ctrl + left, right or middle: pan }
  FPanning := (Button = mbRight) or (Button = mbMiddle) or
    ((Button = mbLeft) and (ssCtrl in Shift));
  FDragging := (Button = mbLeft) and not FPanning;
  FDragX := X;
  FDragY := Y;
end;

procedure TPzView3D.MouseMove(Sender: TObject; Shift: TShiftState; X, Y: Integer);
var
  s: Single;
begin
  if FDragging then
    FCamera.Orbit((FDragX - X) * 0.008, (Y - FDragY) * 0.008)
  else if FPanning then
  begin
    s := FCamera.Distance * 0.0015;
    FPanX := FPanX + (X - FDragX) * s;
    FPanY := FPanY - (Y - FDragY) * s;
  end
  else
    Exit;
  FDragX := X;
  FDragY := Y;
  Refresh;
end;

procedure TPzView3D.MouseUp(Sender: TObject; Button: TMouseButton;
  Shift: TShiftState; X, Y: Integer);
begin
  FDragging := False;
  FPanning := False;
end;

procedure TPzView3D.MouseWheel(Sender: TObject; Shift: TShiftState;
  WheelDelta: Integer; MousePos: TPoint; var Handled: Boolean);
begin
  FCamera.Zoom(WheelDelta / 120);
  Refresh;
  Handled := True;
end;

{ -------------------------------------------------------------- the form --- }

constructor TPzView3DForm.CreateViewer(AOwner: TComponent);
var
  Bar, Host: TPanel;
  B: TButton;
begin
  inherited CreateNew(AOwner);
  Caption := '3-D Viewer';
  Width := 900;
  Height := 700;
  Position := poOwnerFormCenter;
  OnClose := @FormClose;
  Bar := TPanel.Create(Self);
  Bar.Parent := Self;
  Bar.Align := alTop;
  Bar.Height := 40;
  Bar.BevelOuter := bvNone;
  B := TButton.Create(Self);
  B.Parent := Bar;
  B.SetBounds(6, 5, 90, 30);
  B.Caption := 'Open…';
  B.OnClick := @OpenClick;
  B := TButton.Create(Self);
  B.Parent := Bar;
  B.SetBounds(102, 5, 100, 30);
  B.Caption := 'Reset View';
  B.OnClick := @ResetClick;
  FEdges := TCheckBox.Create(Self);
  FEdges.Parent := Bar;
  FEdges.SetBounds(212, 9, 80, 24);
  FEdges.Caption := 'Edges';
  FEdges.OnClick := @EdgesClick;
  FInfo := TLabel.Create(Self);
  FInfo.Parent := Bar;
  FInfo.SetBounds(300, 12, 590, 20);
  FInfo.Anchors := [akLeft, akTop, akRight];
  FInfo.Caption := 'drag: turn   right-drag: move   wheel: zoom';
  Host := TPanel.Create(Self);
  Host.Parent := Self;
  Host.Align := alClient;
  Host.BevelOuter := bvNone;
  FView := TPzView3D.Create(Host);
  Caption := '3-D Viewer (' + FView.Backend + ')';
end;

destructor TPzView3DForm.Destroy;
begin
  FView.Free;
  if Viewer = Self then
    Viewer := nil;
  inherited Destroy;
end;

procedure TPzView3DForm.FormClose(Sender: TObject; var CloseAction: TCloseAction);
begin
  CloseAction := caFree;
end;

function TPzView3DForm.LoadFile(const AFileName: string): Boolean;
var
  M: TI2MMesh;
begin
  M := TI2MMesh.Create;
  Result := M.LoadFromFile(AFileName);
  if not Result then
  begin
    MessageDlg('3-D Viewer', 'Cannot show ' + ExtractFileName(AFileName) +
      ': ' + M.Error,
      mtError, [mbOK], 0);
    M.Free;
    Exit;
  end;
  Caption := '3-D Viewer - ' + ExtractFileName(AFileName) + ' (' + FView.Backend + ')';
  FInfo.Caption := Format('%d vertices, %d triangles   (drag: turn, right-drag: move, ' +
    'wheel: zoom)', [M.NodeCount, M.FaceCount]);
  FInfo.Hint := 'OpenGL: ' + FView.Backend;
  FInfo.ShowHint := True;
  FView.SetMesh(M);
  FEdges.Checked := FView.ShowEdges;
end;

procedure TPzView3DForm.OpenClick(Sender: TObject);
var
  D: TOpenDialog;
begin
  D := TOpenDialog.Create(nil);
  try
    D.Title := 'Open a 3-D model';
    D.Filter := '3-D models (*.bmsh;*.jmsh;*.off;*.stl)|*.bmsh;*.jmsh;*.off;*.stl|All files|*';
    if D.Execute then
      LoadFile(D.FileName);
  finally
    D.Free;
  end;
end;

procedure TPzView3DForm.ResetClick(Sender: TObject);
begin
  FView.ResetView;
end;

procedure TPzView3DForm.EdgesClick(Sender: TObject);
begin
  FView.ShowEdges := FEdges.Checked;
  FView.Refresh;
end;

procedure PzShow3D(const AFileName: string);
begin
  if Viewer = nil then
    Viewer := TPzView3DForm.CreateViewer(Application);
  Viewer.Show;
  { (the GL control needs its window before the mesh goes to the GPU) }
  Application.ProcessMessages;
  if AFileName <> '' then
    Viewer.LoadFile(AFileName);
  Viewer.BringToFront;
end;

end.
