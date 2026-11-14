{ Custom-drawn controls: the continuous library grid (Picasa style, all
  folders in one scroll with folder headers), the image viewer and the
  filmstrip. }
unit pzviews;

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Controls, Graphics, StdCtrls, ExtCtrls, Forms, LCLType, LCLIntf,
  GraphType, IntfGraphics, pzcorebind, pzlibrary;

const
  clPzBack = TColor($262626);
  clPzHeader = TColor($D8D8D8);
  clPzSub = TColor($8C8C8C);
  clPzSel = TColor($E0A040);  // BGR: a warm blue-ish highlight
  clPzCell = TColor($333333);
  HEADER_H = 40;
  CELL_PAD = 10;
  MAX_BITMAPS = 2500;

type
  TPzPhotoEvent = procedure(Sender: TObject; P: TPzPhoto) of object;
  TPzSelMode = (smReplace, smToggle, smRange);

  { TPzGrid }

  TPzGrid = class(TCustomControl)
  private
    FLib: TPzLibrary;
    FScroll: TScrollBar;
    FThumbSize: Integer;
    FScrollY: Integer;
    FTotalH: Integer;
    FCols: Integer;
    FCell: Integer;
    FShown: TList;        // folders currently laid out
    FSelected: TPzPhoto;  // focus
    FAnchor: TPzPhoto;    // start of a shift-click range
    FSel: TList;          // the selection, in click order
    FFolderIcon: TBitmap;
    FStarOnly: Boolean;
    FShowHidden: Boolean;
    FSmartOn: Boolean;
    FPersonOnly: Boolean;
    FFilter: string;
    FOnOpen: TPzPhotoEvent;
    FOnSelect: TPzPhotoEvent;
    FOnTopFolder: TNotifyEvent;
    FLruClock: Int64;
    FBitmapCount: Integer;
    FLastTop: TPzFolder;
    FPaintPixels: Int64;
    FTmrUpload: TTimer;
    FLastPaint: Double;
    procedure UploadTimer(Sender: TObject);
    function OnScreen(P: TPzPhoto; out R: TRect): Boolean;
    procedure ScrollChange(Sender: TObject);
    function ShownIndex(P: TPzPhoto): Integer;
    procedure SetThumbSize(AValue: Integer);
    procedure SetStarOnly(AValue: Boolean);
    procedure SetShowHidden(AValue: Boolean);
    procedure SetFilter(const AValue: string);
    function CellRect(F: TPzFolder; i: Integer): TRect;
    function PhotoVisible(P: TPzPhoto): Boolean;
    procedure EvictBitmaps;
  protected
    procedure Paint; override;
    procedure Resize; override;
    procedure MouseDown(Button: TMouseButton; Shift: TShiftState;
      X, Y: Integer); override;
    procedure DblClick; override;
    function DoMouseWheel(Shift: TShiftState; WheelDelta: Integer;
      MousePos: TPoint): Boolean; override;
    procedure KeyDown(var Key: Word; Shift: TShiftState); override;
  public
    constructor Create(AOwner: TComponent); override;
    destructor Destroy; override;
    procedure Relayout;
    procedure SetScrollY(Y: Integer);
    function HitTest(X, Y: Integer): TPzPhoto;
    function HitFolder(X, Y: Integer): TPzFolder;   // the folder under a point
    procedure ScrollToFolder(F: TPzFolder);
    procedure EnsureVisible(P: TPzPhoto);
    { the first photo of the row at the top of the view (where to come back
      to), and scrolling so its row is at the top again }
    function TopPhoto: TPzPhoto;
    procedure ScrollToPhoto(P: TPzPhoto);
    procedure Select(P: TPzPhoto; Mode: TPzSelMode = smReplace);
    procedure ClearSelection;
    procedure Forget(P: TPzPhoto);  // drop references to a removed photo
    procedure SelectAllInFolder(F: TPzFolder);
    function OrderKey(P: TPzPhoto): Int64;
    procedure SetFolderIcon(B: TBitmap);
    { a thumbnail for P: a bitmap now when it is on screen (or the grid is
      not shown), else kept decoded until it is; takes Img's pixels }
    procedure ThumbArrived(P: TPzPhoto; var Img: Tpz_image);
    function TopFolder: TPzFolder;
    { pixels painted so far (the clip areas): what a remote display is sent }
    property PaintPixels: Int64 read FPaintPixels;
    function IsShown(P: TPzPhoto): Boolean;
    procedure SelectionList(L: TList);
    function NextPhoto(P: TPzPhoto; Delta: Integer): TPzPhoto;
    function VisibleReady(out Total, Ready: Integer): Boolean;
    property ScrollY: Integer read FScrollY;
    property TotalHeight: Integer read FTotalH;
    property Lib: TPzLibrary read FLib write FLib;
    property ThumbSize: Integer read FThumbSize write SetThumbSize;
    property Selected: TPzPhoto read FSelected;
    property StarOnly: Boolean read FStarOnly write SetStarOnly;
    property ShowHidden: Boolean read FShowHidden write SetShowHidden;
    { photos with SmartHit count as matches of the search too }
    property SmartOn: Boolean read FSmartOn write FSmartOn;
    { only the photos with PersonHit (a person picked in People) }
    property PersonOnly: Boolean read FPersonOnly write FPersonOnly;
    property Filter: string read FFilter write SetFilter;
    property OnOpen: TPzPhotoEvent read FOnOpen write FOnOpen;
    property OnSelect: TPzPhotoEvent read FOnSelect write FOnSelect;
    property OnTopFolder: TNotifyEvent read FOnTopFolder write FOnTopFolder;
    property OnContextPopup;
    property Shown: TList read FShown;
  end;

  TPzViewMode = (vmNormal, vmCrop, vmPick);
  TPzWheelEvent = procedure(Sender: TObject; Delta: Integer) of object;
  TPzPickEvent = procedure(Sender: TObject; NX, NY: Double) of object;

  { TPzViewer }

  TPzViewer = class(TCustomControl)
  private
    FBmp: TBitmap;        // rendered image (owned)
    FPlaceholder: TBitmap; // not owned
    FZoom100: Boolean;
    FZoomU, FZoomV: Double;  // 1:1: the image point (0..1) at the view's centre
    FStartU, FStartV: Double;
    FDragging: Boolean;
    FDragStart: TPoint;
    FMoved: Boolean;         // the press became a drag
    FIgnoreUp: Boolean;      // the release of the double-click that zoomed in
    FHandCursor, FGrabCursor: TCursor;
    FOnZoomAt: TPzPickEvent;
    FOnUnzoom: TNotifyEvent;
    FOnWheelNav: TPzWheelEvent;
    FMode: TPzViewMode;
    FCropAspect: Double; // 0 = free
    FCropA, FCropB: TPoint; // in image coords of FBmp
    FHasCrop: Boolean;
    FOnPick: TPzPickEvent;
    FOnNav: TNotifyEvent;
    FInfo: string;
    FShowGrid: Boolean;
    { 1:1 is drawn from tiles cut out of the rendered image on demand, so
      only what is on screen goes to the X server: a whole 16 MP bitmap costs
      0.7 s to upload over a remote display (x2go/NX), a tile ~1.5 ms }
    FZImg: Tpz_image;        // the image shown at 1:1 (owned); may be a preview
    FZW, FZH: Integer;       // its size at 1:1 (> FZImg's size for a preview)
    FTiles: array of TBitmap;
    FTileUse: array of Int64;
    FTileCols, FTileRows, FTileCount: Integer;
    FTileClock: Int64;
    FTmrTiles: TTimer;
    { a sharper image over part of the 1:1 view (the AI upscale of what is
      on screen), at FPatchR in 1:1 coordinates }
    FPatch: Tpz_image;
    FPatchR: TRect;
    FOnPanned: TNotifyEvent;
    { a thin bar along the image's bottom edge while AI works: filled to
      FProgress (0..1), or a sliding segment when the share done is unknown }
    FBusy: Boolean;
    FProgress: Double;   // < 0: unknown
    FBusyPhase: Integer;
    FTmrBusy: TTimer;
    procedure BusyTimer(Sender: TObject);
    function BarRect: TRect;
    procedure InvalidateBar;
    function HasZoomImage: Boolean;
    function ZoomW: Integer;
    function ZoomH: Integer;
    procedure ClearTiles;
    function GetTile(tx, ty: Integer): TBitmap;
    function MakeTile(tx, ty: Integer): TBitmap;
    procedure VisibleTiles(out tx0, ty0, tx1, ty1: Integer);
    procedure TilesTimer(Sender: TObject);
    procedure SetZoom100(AValue: Boolean);
    procedure SetShowGrid(AValue: Boolean);
    function ImageRect: TRect;
    function ToImage(X, Y: Integer): TPoint;
  protected
    procedure Paint; override;
    procedure MouseDown(Button: TMouseButton; Shift: TShiftState;
      X, Y: Integer); override;
    procedure MouseMove(Shift: TShiftState; X, Y: Integer); override;
    procedure MouseUp(Button: TMouseButton; Shift: TShiftState; X, Y: Integer); override;
    function DoMouseWheel(Shift: TShiftState; WheelDelta: Integer;
      MousePos: TPoint): Boolean; override;
  public
    constructor Create(AOwner: TComponent); override;
    destructor Destroy; override;
    procedure SetZoomCenter(U, V: Double);
    function FitPointToImage(X, Y: Integer; out U, V: Double): Boolean;
    procedure SetImage(B: TBitmap);   // takes ownership
    { the 1:1 image, shown at LW x LH (larger: an enlarged preview); takes
      ownership of Img's pixels }
    procedure SetZoomImage(var Img: Tpz_image; LW, LH: Integer);
    procedure ClearZoomImage;
    { the AI progress bar: Busy off hides it; Done < 0 slides }
    procedure SetBusy(ABusy: Boolean; Done: Double = -1);
    procedure SetPlaceholder(B: TBitmap);
    procedure SetMode(M: TPzViewMode);
    function CropRectNorm(out L, T, R, B: Double): Boolean;
    property Zoom100: Boolean read FZoom100 write SetZoom100;
    property HandCursor: TCursor read FHandCursor write FHandCursor;
    property GrabCursor: TCursor read FGrabCursor write FGrabCursor;
    property OnZoomAt: TPzPickEvent read FOnZoomAt write FOnZoomAt;
    property OnUnzoom: TNotifyEvent read FOnUnzoom write FOnUnzoom;
    { the 1:1 view's centre (0..1 of the image); OnPanned when a drag ends }
    property ZoomU: Double read FZoomU;
    property ZoomV: Double read FZoomV;
    property OnPanned: TNotifyEvent read FOnPanned write FOnPanned;
    { the patch (takes P's pixels; R in 1:1 coordinates); cleared with the
      zoom image }
    procedure SetZoomPatch(var P: Tpz_image; const R: TRect);
    function HasPatch(const R: TRect): Boolean;
    property OnWheelNav: TPzWheelEvent read FOnWheelNav write FOnWheelNav;
    property OnContextPopup;
    property ShowGrid: Boolean read FShowGrid write SetShowGrid;
    property Mode: TPzViewMode read FMode;
    property CropAspect: Double read FCropAspect write FCropAspect;
    property OnPick: TPzPickEvent read FOnPick write FOnPick;
    property Info: string read FInfo write FInfo;
    property Bmp: TBitmap read FBmp;
  end;

  { TPzStrip }

  TPzStrip = class(TCustomControl)
  private
    FFolder: TPzFolder;
    FCurrent: TPzPhoto;
    FOffset: Integer;
    FOnPick: TPzPhotoEvent;
    FLib: TPzLibrary;
    FThumbSize: Integer;
    function ItemW: Integer;
  protected
    procedure Paint; override;
    procedure MouseDown(Button: TMouseButton; Shift: TShiftState;
      X, Y: Integer); override;
    function DoMouseWheel(Shift: TShiftState; WheelDelta: Integer;
      MousePos: TPoint): Boolean; override;
  public
    constructor Create(AOwner: TComponent); override;
    procedure SetCurrent(P: TPzPhoto);
    property Lib: TPzLibrary read FLib write FLib;
    property ThumbSize: Integer read FThumbSize write FThumbSize;
    property OnPick: TPzPhotoEvent read FOnPick write FOnPick;
  end;

  { TPzCurveEdit: a tone curve: click to add a point, drag to move it, drag
    it out of the box (or right-click it) to remove it, double-click for a
    straight line again. OnChange while dragging and at the end. }

  TPzCurveEdit = class(TCustomControl)
  private
    FX, FY: array of Integer;  // the points, 0..255, x increasing
    FDrag: Integer;            // the point being dragged, -1 none
    FOnChange: TNotifyEvent;
    function ToCurve(PX, PY: Integer; out X, Y: Integer): Boolean;
    function PointAt(PX, PY: Integer): Integer;
    procedure Changed;
  protected
    procedure Paint; override;
    procedure MouseDown(Button: TMouseButton; Shift: TShiftState;
      X, Y: Integer); override;
    procedure MouseMove(Shift: TShiftState; X, Y: Integer); override;
    procedure MouseUp(Button: TMouseButton; Shift: TShiftState; X, Y: Integer); override;
    procedure DblClick; override;
  public
    constructor Create(AOwner: TComponent); override;
    procedure Reset;
    { "x:y/x:y/..."; '' (or a straight line) is no curve }
    function GetPoints: string;
    procedure SetPoints(const S: string);
    function IsIdentity: Boolean;
    property OnChange: TNotifyEvent read FOnChange write FOnChange;
  end;

  { TPzHistogram: Picasa's "Histogram & Camera Information" box }

  TPzHistogram = class(TCustomControl)
  private
    FHist: Tpz_hist;
    FHave: Boolean;
    FLines: TStringList;
  protected
    procedure Paint; override;
  public
    constructor Create(AOwner: TComponent); override;
    destructor Destroy; override;
    procedure SetHistogram(const H: Tpz_hist);
    procedure Clear;
    property Lines: TStringList read FLines;
  end;

  { TPzTray: Picasa's photo tray -- the held photos and the selection }

  TPzTray = class(TCustomControl)
  private
    FPhotos: TList;   // not owned
    FOffset: Integer;
    FLib: TPzLibrary;
    FThumbSize: Integer;
    FOnPick: TPzPhotoEvent;
    function ItemW: Integer;
  protected
    procedure Paint; override;
    procedure MouseDown(Button: TMouseButton; Shift: TShiftState;
      X, Y: Integer); override;
    function DoMouseWheel(Shift: TShiftState; WheelDelta: Integer;
      MousePos: TPoint): Boolean; override;
  public
    constructor Create(AOwner: TComponent); override;
    destructor Destroy; override;
    procedure SetPhotos(L: TList);
    property Photos: TList read FPhotos;
    property Lib: TPzLibrary read FLib write FLib;
    property ThumbSize: Integer read FThumbSize write FThumbSize;
    property OnPick: TPzPhotoEvent read FOnPick write FOnPick;
  end;

function ImageToBitmap(const Img: Tpz_image): TBitmap;

var
  { bitmaps made from images so far: each is an upload to the X server }
  PzUploads: Int64 = 0;

{ the photo's thumbnail as a bitmap (made from its decoded thumbnail when
  there is only that); nil when there is none }
function PzEnsureBmp(P: TPzPhoto): TBitmap;
procedure DrawStar(C: TCanvas; X, Y, R: Integer);
{ a crossed-out eye: the photo is hidden (shown only with 'show hidden') }
procedure DrawHiddenMark(C: TCanvas; X, Y, R: Integer);

implementation

uses
  Math, pzrender;

function ImageToBitmap(const Img: Tpz_image): TBitmap;
var
  Raw: TRawImage;
begin
  Inc(PzUploads);
  Result := TBitmap.Create;
  if (Img.px = nil) or (Img.w <= 0) or (Img.h <= 0) then
    Exit;
  Raw.Init;
  Raw.Description.Init_BPP32_B8G8R8_BIO_TTB(Img.w, Img.h);
  Raw.Data := PByte(Img.px);
  Raw.DataSize := PtrUInt(Img.w) * PtrUInt(Img.h) * 4;
  Result.LoadFromRawImage(Raw, False);
end;

function PzEnsureBmp(P: TPzPhoto): TBitmap;
begin
  if (P.Bmp = nil) and (P.Pend.px <> nil) then
  begin
    P.Bmp := ImageToBitmap(P.Pend);
    pz_free(@P.Pend);
  end;
  Result := P.Bmp;
end;

procedure DrawHiddenMark(C: TCanvas; X, Y, R: Integer);
begin
  C.Pen.Style := psSolid;
  C.Brush.Style := bsSolid;
  C.Brush.Color := TColor($404040);
  C.Pen.Color := TColor($404040);
  C.Ellipse(X - R - 3, Y - R - 3, X + R + 4, Y + R + 4);
  C.Pen.Color := TColor($F0F0F0);
  C.Pen.Width := 1;
  C.Brush.Style := bsClear;
  C.Ellipse(X - R, Y - R div 2, X + R + 1, Y + R div 2 + 1);
  C.Brush.Style := bsSolid;
  C.Brush.Color := TColor($F0F0F0);
  C.Ellipse(X - 2, Y - 2, X + 3, Y + 3);
  C.Pen.Color := TColor($6060FF); // red slash (BGR)
  C.Pen.Width := 2;
  C.Line(X - R, Y + R, X + R, Y - R);
  C.Pen.Width := 1;
end;

procedure DrawStar(C: TCanvas; X, Y, R: Integer);
var
  Pts: array[0..9] of TPoint;
  i: Integer;
  a, rr: Double;
begin
  for i := 0 to 9 do
  begin
    a := -Pi / 2 + i * Pi / 5;
    if Odd(i) then rr := R * 0.45
    else
      rr := R;
    Pts[i] := Point(X + Round(Cos(a) * rr), Y + Round(Sin(a) * rr));
  end;
  C.Pen.Color := TColor($202020);
  C.Brush.Color := TColor($30C8F8);
  C.Polygon(Pts);
end;

{ TPzGrid }

constructor TPzGrid.Create(AOwner: TComponent);
begin
  inherited Create(AOwner);
  FShown := TList.Create;
  FSel := TList.Create;
  FThumbSize := 160;
  Color := clPzBack;
  TabStop := True;
  DoubleBuffered := True;
  FTmrUpload := TTimer.Create(Self);
  FTmrUpload.Enabled := False;
  FTmrUpload.Interval := 40;
  FTmrUpload.OnTimer := @UploadTimer;
  FScroll := TScrollBar.Create(Self);
  FScroll.Kind := sbVertical;
  FScroll.Align := alRight;
  FScroll.Parent := Self;
  FScroll.OnChange := @ScrollChange;
  FScroll.TabStop := False;
end;

destructor TPzGrid.Destroy;
begin
  FShown.Free;
  FSel.Free;
  FFolderIcon.Free;
  inherited Destroy;
end;

procedure TPzGrid.ScrollChange(Sender: TObject);
begin
  if FScroll.Position <> FScrollY then
  begin
    FScrollY := FScroll.Position;
    Invalidate;
  end;
end;

procedure TPzGrid.SetThumbSize(AValue: Integer);
var
  Anchor: TPzPhoto;
  OldTop: TPzFolder;
  Rel: Double;
begin
  if AValue = FThumbSize then
    Exit;
  { keep the folder at the top of the view anchored while resizing }
  OldTop := TopFolder;
  Rel := 0;
  if (OldTop <> nil) and (OldTop.Height > 0) then
    Rel := (FScrollY - OldTop.Top) / OldTop.Height;
  FThumbSize := AValue;
  Relayout;
  if OldTop <> nil then
    SetScrollY(OldTop.Top + Round(Rel * OldTop.Height));
  Anchor := FSelected;
  if Anchor <> nil then
    EnsureVisible(Anchor);
  Invalidate;
end;

procedure TPzGrid.SetStarOnly(AValue: Boolean);
begin
  if FStarOnly = AValue then
    Exit;
  FStarOnly := AValue;
  Relayout;
  SetScrollY(0);
end;

procedure TPzGrid.SetShowHidden(AValue: Boolean);
begin
  if FShowHidden = AValue then
    Exit;
  FShowHidden := AValue;
  Relayout;
end;

procedure TPzGrid.SetFilter(const AValue: string);
begin
  if FFilter = AValue then
    Exit;
  FFilter := AValue;
  Relayout;
  SetScrollY(0);
end;

function TPzGrid.IsShown(P: TPzPhoto): Boolean;
begin
  Result := (P <> nil) and (not FStarOnly or P.Star) and
    (not FPersonOnly or P.PersonHit) and (FShowHidden or not P.Hidden) and
    ((FFilter = '') or P.FilterHit or (FSmartOn and P.SmartHit) or
    ((P.Folder <> nil) and P.Folder.FilterAll));
end;

procedure TPzGrid.Relayout;
var
  i, k, n, Y, W, Rows: Integer;
  F: TPzFolder;
  Low: string;
begin
  FShown.Clear;
  if FLib = nil then
    Exit;
  FCell := FThumbSize + CELL_PAD;
  W := ClientWidth - FScroll.Width - CELL_PAD;
  FCols := Max(1, W div FCell);
  Y := 0;
  Low := LowerCase(FFilter);
  for i := 0 to FLib.Folders.Count - 1 do
  begin
    F := TPzFolder(FLib.Folders[i]);
    F.Visible := False;
    { like Picasa's search: a matching folder shows all of it, otherwise
      only the photos whose name or tags match }
    F.FilterAll := (Low = '') or (Pos(Low, LowerCase(F.Path)) > 0);
    if not F.FilterAll then
    begin
      F.EnsureIni;
      for k := 0 to F.Count - 1 do
        F.Photo(k).FilterHit :=
          Pos(Low, LowerCase(F.Photo(k).Name + ' ' + F.Photo(k).Keywords +
          ' ' + F.Photo(k).Caption + ' ' + F.Photo(k).People + ' ' +
          F.Photo(k).Scene)) > 0;
    end;
    if FStarOnly then
      F.EnsureIni;
    if FStarOnly or FPersonOnly or not F.FilterAll or not FShowHidden then
    begin
      n := 0;
      for k := 0 to F.Count - 1 do
        if IsShown(F.Photo(k)) then
          Inc(n);
    end
    else
      n := F.Count;
    F.ShownCount := n;
    if n = 0 then
      Continue;
    F.Visible := True;
    Rows := (n + FCols - 1) div FCols;
    F.Top := Y;
    F.Height := HEADER_H + Rows * FCell + CELL_PAD;
    Inc(Y, F.Height);
    FShown.Add(F);
  end;
  FTotalH := Y;
  FScroll.Max := Max(0, FTotalH);
  FScroll.PageSize := Max(1, ClientHeight);
  FScroll.LargeChange := Max(1, ClientHeight - FCell);
  FScroll.SmallChange := Max(1, FCell div 3);
  if FScrollY > Max(0, FTotalH - ClientHeight) then
    SetScrollY(FTotalH - ClientHeight);
  Invalidate;
end;

procedure TPzGrid.SetScrollY(Y: Integer);
begin
  Y := Max(0, Min(Y, FTotalH - ClientHeight));
  if Y = FScrollY then
    Exit;
  FScrollY := Y;
  FScroll.Position := Y;
  Invalidate;
end;

procedure TPzGrid.Resize;
begin
  inherited Resize;
  Relayout;
end;

{ position of the i-th shown photo of a folder, in content coordinates }
function TPzGrid.CellRect(F: TPzFolder; i: Integer): TRect;
var
  r, c: Integer;
begin
  r := i div FCols;
  c := i mod FCols;
  Result.Left := CELL_PAD + c * FCell;
  Result.Top := F.Top + HEADER_H + r * FCell;
  Result.Right := Result.Left + FThumbSize;
  Result.Bottom := Result.Top + FThumbSize;
end;

function TPzGrid.PhotoVisible(P: TPzPhoto): Boolean;
begin
  Result := IsShown(P) and (P.Folder <> nil) and P.Folder.Visible;
end;

procedure SortInt64(var A: array of Int64; L, R: Integer);
var
  i, j: Integer;
  p, t: Int64;
begin
  while L < R do
  begin
    i := L;
    j := R;
    p := A[(L + R) shr 1];
    repeat
      while A[i] < p do Inc(i);
      while A[j] > p do Dec(j);
      if i <= j then
      begin
        t := A[i];
        A[i] := A[j];
        A[j] := t;
        Inc(i);
        Dec(j);
      end;
    until i > j;
    if j - L < R - i then
    begin
      SortInt64(A, L, j);
      L := i;
    end
    else
    begin
      SortInt64(A, i, R);
      R := j;
    end;
  end;
end;

procedure TPzGrid.EvictBitmaps;
var
  i, k, n: Integer;
  F: TPzFolder;
  P: TPzPhoto;
  Stamps: array of Int64;
  Cut: Int64;
begin
  { drop the least recently drawn bitmaps, down to 80% of the budget }
  SetLength(Stamps, 0);
  n := 0;
  for i := 0 to FLib.Folders.Count - 1 do
  begin
    F := TPzFolder(FLib.Folders[i]);
    for k := 0 to F.Count - 1 do
      if (F.Photo(k).Bmp <> nil) or (F.Photo(k).Pend.px <> nil) then
      begin
        if n >= Length(Stamps) then
          SetLength(Stamps, n * 2 + 256);
        Stamps[n] := F.Photo(k).LruStamp;
        Inc(n);
      end;
  end;
  if n <= MAX_BITMAPS then
  begin
    FBitmapCount := n;
    Exit;
  end;
  SetLength(Stamps, n);
  { find cut-off stamp by partial sort }
  SortInt64(Stamps, 0, n - 1);
  Cut := Stamps[n - (MAX_BITMAPS * 8) div 10];
  FBitmapCount := 0;
  for i := 0 to FLib.Folders.Count - 1 do
  begin
    F := TPzFolder(FLib.Folders[i]);
    for k := 0 to F.Count - 1 do
    begin
      P := F.Photo(k);
      if (P.Bmp <> nil) or (P.Pend.px <> nil) then
      begin
        if P.LruStamp < Cut then
        begin
          FreeAndNil(P.Bmp);
          pz_free(@P.Pend);
        end
        else
          Inc(FBitmapCount);
      end;
    end;
  end;
end;

{ is P's cell (partly) on screen? R: the cell, in window coordinates }
function TPzGrid.OnScreen(P: TPzPhoto; out R: TRect): Boolean;
begin
  R := Rect(0, 0, 0, 0);
  if not PhotoVisible(P) then
    Exit(False);
  R := CellRect(P.Folder, ShownIndex(P));
  OffsetRect(R, 0, -FScrollY);
  InflateRect(R, 5, 5);
  Result := (R.Bottom > 0) and (R.Top < ClientHeight);
end;

procedure TPzGrid.ThumbArrived(P: TPzPhoto; var Img: Tpz_image);
var
  R: TRect;
begin
  FreeAndNil(P.Bmp);
  pz_free(@P.Pend);
  Inc(FLruClock);
  P.LruStamp := FLruClock;
  Inc(FBitmapCount);
  if FBitmapCount > MAX_BITMAPS + 200 then
    EvictBitmaps;
  { on screen: a bitmap now, and only its cell repainted (a whole repaint
    per arriving thumbnail is free locally, but over a remote display each
    one is encoded and sent). Off screen (the prefetched rows): kept decoded,
    uploaded when it comes on screen or when the grid is idle }
  if not (Visible and HandleAllocated) then
  begin
    P.Bmp := ImageToBitmap(Img);
    pz_free(@Img);
    Exit;
  end;
  if OnScreen(P, R) then
  begin
    P.Bmp := ImageToBitmap(Img);
    pz_free(@Img);
    InvalidateRect(Handle, @R, False);
  end
  else
  begin
    P.Pend := Img;
    PzInit(Img);
    FTmrUpload.Enabled := True;
  end;
end;

{ idle: upload a few of the decoded thumbnails nearest the view (within a
  screen above and below), so a short scroll finds them on the server;
  never while the grid is being scrolled or painted }
procedure TPzGrid.UploadTimer(Sender: TObject);
var
  i, k, idx, n, j, FirstRow, LastRow, Y0, Y1: Integer;
  F: TPzFolder;
  P: TPzPhoto;
  More: Boolean;
begin
  if (FLib = nil) or not Visible then
  begin
    FTmrUpload.Enabled := False;
    Exit;
  end;
  if NowSeconds - FLastPaint < 0.15 then
    Exit;
  Y0 := FScrollY - ClientHeight;
  Y1 := FScrollY + 2 * ClientHeight;
  n := 0;
  More := False;
  for i := 0 to FShown.Count - 1 do
  begin
    F := TPzFolder(FShown[i]);
    if (F.Top + F.Height < Y0) or (F.Top > Y1) then
      Continue;
    FirstRow := Max(0, (Y0 - F.Top - HEADER_H) div FCell);
    LastRow := (Y1 - F.Top - HEADER_H) div FCell;
    idx := -1;
    for k := 0 to F.Count - 1 do
    begin
      P := F.Photo(k);
      if not IsShown(P) then
        Continue;
      Inc(idx);
      j := idx div FCols;
      if j < FirstRow then
        Continue;
      if j > LastRow then
        Break;
      if (P.Bmp = nil) and (P.Pend.px <> nil) then
      begin
        if n >= 3 then
        begin
          More := True;
          Break;
        end;
        PzEnsureBmp(P);
        Inc(n);
      end;
    end;
    if More then
      Break;
  end;
  FTmrUpload.Enabled := More;
end;

{ the photo's place among its folder's shown photos }
function TPzGrid.ShownIndex(P: TPzPhoto): Integer;
var
  k: Integer;
  F: TPzFolder;
begin
  F := P.Folder;
  if not (FStarOnly or FPersonOnly or not F.FilterAll or not FShowHidden) then
    Exit(P.Index);
  Result := 0;
  for k := 0 to F.Count - 1 do
  begin
    if F.Photo(k) = P then
      Exit;
    if IsShown(F.Photo(k)) then
      Inc(Result);
  end;
end;

procedure TPzGrid.Paint;
var
  C: TCanvas;
  i, k, j, idx, Y0, Y1, Lo, Hi, Mid, FirstRow, LastRow: Integer;
  F: TPzFolder;
  P: TPzPhoto;
  R, D: TRect;
  s: Double;
  Hdr, Sub: string;
  Need: TList;
  Key: string;
  Prefetch: Integer;
begin
  C := Canvas;
  FLastPaint := NowSeconds;
  with C.ClipRect do
    Inc(FPaintPixels, Int64(Right - Left) * (Bottom - Top));
  C.Brush.Color := clPzBack;
  C.FillRect(ClientRect);
  if (FLib = nil) or (FShown.Count = 0) then
  begin
    C.Font.Color := clPzSub;
    C.Font.Height := -16;
    C.TextOut(24, 24, 'No photos yet — use "Add Folder" to choose your photo folders.');
    Exit;
  end;
  Inc(FLib.Epoch);
  Need := TList.Create;
  try
    Prefetch := ClientHeight div 2;
    Y0 := FScrollY - Prefetch;
    Y1 := FScrollY + ClientHeight + Prefetch;
    { binary search first visible folder }
    Lo := 0;
    Hi := FShown.Count - 1;
    while Lo < Hi do
    begin
      Mid := (Lo + Hi) div 2;
      F := TPzFolder(FShown[Mid]);
      if F.Top + F.Height <= Y0 then
        Lo := Mid + 1
      else
        Hi := Mid;
    end;
    for i := Lo to FShown.Count - 1 do
    begin
      F := TPzFolder(FShown[i]);
      if F.Top > Y1 then
        Break;
      F.EnsureIni;
      { header }
      if (F.Top + HEADER_H > FScrollY) and (F.Top < FScrollY + ClientHeight) then
      begin
        C.Font.Height := -15;
        C.Font.Style := [fsBold];
        C.Font.Color := clPzHeader;
        Hdr := F.Name;
        C.Brush.Style := bsClear;
        j := CELL_PAD;
        if FFolderIcon <> nil then
        begin
          C.Draw(CELL_PAD, F.Top - FScrollY + (HEADER_H - 4 - FFolderIcon.Height) div
            2, FFolderIcon);
          j := CELL_PAD + FFolderIcon.Width + 8;
        end;
        C.TextOut(j, F.Top - FScrollY + 10, Hdr);
        C.Font.Style := [];
        C.Font.Height := -12;
        C.Font.Color := clPzSub;
        if F.ShownCount < F.Count then
          Sub := Format('%d of %d photos', [F.ShownCount, F.Count])
        else
          Sub := Format('%d photos', [F.Count]);
        if F.Description <> '' then
          Sub := Sub + '   —  ' + F.Description
        else
          Sub := Sub + '   ' + ExtractFileDir(F.Path);
        C.TextOut(j + C.TextWidth(Hdr) * 15 div 12 + 24, F.Top -
          FScrollY + 13, Sub);
        C.Pen.Color := TColor($3A3A3A);
        C.Line(CELL_PAD, F.Top - FScrollY + HEADER_H - 4, ClientWidth -
          FScroll.Width - CELL_PAD,
          F.Top - FScrollY + HEADER_H - 4);
        C.Brush.Style := bsSolid;
      end;
      FirstRow := Max(0, (Y0 - F.Top - HEADER_H) div FCell);
      LastRow := (Y1 - F.Top - HEADER_H) div FCell;
      idx := -1;
      for k := 0 to F.Count - 1 do
      begin
        P := F.Photo(k);
        if not IsShown(P) then
          Continue;
        Inc(idx);
        j := idx div FCols;
        if j < FirstRow then
          Continue;
        if j > LastRow then
          Break;
        R := CellRect(F, idx);
        OffsetRect(R, 0, -FScrollY);
        Key := P.EditKey;
        if ((P.Bmp = nil) and (P.Pend.px = nil)) or (P.BmpSize <> FThumbSize) or
          (P.BmpEdits <> Key) then
        begin
          P.WantEpoch := FLib.Epoch;
          if not P.BmpPending and not P.Failed then
            Need.Add(P);
        end;
        if (R.Bottom < 0) or (R.Top > ClientHeight) then
          Continue;
        PzEnsureBmp(P); // on screen: upload it now
        if P.Selected then
        begin
          C.Brush.Color := clPzSel;
          C.FillRect(Rect(R.Left - 4, R.Top - 4, R.Right + 4, R.Bottom + 4));
        end;
        if P.Bmp <> nil then
        begin
          Inc(FLruClock);
          P.LruStamp := FLruClock;
          s := Min(FThumbSize / P.Bmp.Width, FThumbSize / P.Bmp.Height);
          if (P.BmpSize = FThumbSize) and (s >= 1) then
            s := 1;
          D.Left := 0;
          D.Right := Round(P.Bmp.Width * s);
          D.Top := 0;
          D.Bottom := Round(P.Bmp.Height * s);
          OffsetRect(D, R.Left + (FThumbSize - D.Right) div 2, R.Top +
            (FThumbSize - D.Bottom) div 2);
          if (D.Right - D.Left = P.Bmp.Width) and (D.Bottom - D.Top = P.Bmp.Height) then
            C.Draw(D.Left, D.Top, P.Bmp)
          else
            C.StretchDraw(D, P.Bmp);
        end
        else
        begin
          C.Brush.Color := clPzCell;
          C.FillRect(Rect(R.Left + FThumbSize div 8, R.Top + FThumbSize div
            4, R.Right - FThumbSize div 8, R.Bottom - FThumbSize div 4));
          if P.Failed then
          begin
            C.Font.Color := clPzSub;
            C.Font.Height := -11;
            C.Brush.Style := bsClear;
            C.TextOut(R.Left + 8, R.Top + FThumbSize div 2 - 6, P.Name);
            C.Brush.Style := bsSolid;
          end;
        end;
        if P.Star then
          DrawStar(C, R.Left + 10, R.Bottom - 10, 7);
        if P.Hidden then
          DrawHiddenMark(C, R.Left + 12, R.Top + 12, 7);
        if P.IsRaw and (FThumbSize >= 96) then
        begin
          C.Font.Height := -9;
          C.Font.Style := [fsBold];
          C.Font.Color := TColor($E0E0E0);
          C.Brush.Color := TColor($505050);
          C.TextOut(R.Right - C.TextWidth('RAW') - 6, R.Bottom - 14, 'RAW');
          C.Font.Style := [];
        end;
      end;
    end;
    { request missing thumbnails: farthest first so the LIFO queue serves the
      visible middle of the window first }
    for i := Need.Count - 1 downto 0 do
      FLib.RequestThumb(TPzPhoto(Need[i]), FThumbSize);
  finally
    Need.Free;
  end;
  F := TopFolder;
  if (F <> FLastTop) then
  begin
    FLastTop := F;
    if Assigned(FOnTopFolder) then
      FOnTopFolder(Self);
  end;
end;

function TPzGrid.TopFolder: TPzFolder;
var
  Lo, Hi, Mid: Integer;
  F: TPzFolder;
begin
  Result := nil;
  if FShown.Count = 0 then
    Exit;
  Lo := 0;
  Hi := FShown.Count - 1;
  while Lo < Hi do
  begin
    Mid := (Lo + Hi) div 2;
    F := TPzFolder(FShown[Mid]);
    if F.Top + F.Height <= FScrollY + 1 then
      Lo := Mid + 1
    else
      Hi := Mid;
  end;
  Result := TPzFolder(FShown[Lo]);
end;

function TPzGrid.HitTest(X, Y: Integer): TPzPhoto;
var
  i, k, idx, r, c, cy: Integer;
  F: TPzFolder;
begin
  Result := nil;
  cy := Y + FScrollY;
  for i := 0 to FShown.Count - 1 do
  begin
    F := TPzFolder(FShown[i]);
    if (cy >= F.Top + HEADER_H) and (cy < F.Top + F.Height) then
    begin
      r := (cy - F.Top - HEADER_H) div FCell;
      c := (X - CELL_PAD div 2) div FCell;
      if (c < 0) or (c >= FCols) then
        Exit;
      idx := r * FCols + c;
      for k := 0 to F.Count - 1 do
      begin
        if not IsShown(F.Photo(k)) then
          Continue;
        if idx = 0 then
          Exit(F.Photo(k));
        Dec(idx);
      end;
      Exit;
    end;
  end;
end;

function TPzGrid.OrderKey(P: TPzPhoto): Int64;
begin
  Result := Int64(FShown.IndexOf(P.Folder)) * 10000000 + P.Index;
end;

procedure TPzGrid.ClearSelection;
var
  i: Integer;
begin
  for i := 0 to FSel.Count - 1 do
    TPzPhoto(FSel[i]).Selected := False;
  FSel.Clear;
  Invalidate;
end;

procedure TPzGrid.Forget(P: TPzPhoto);
begin
  FSel.Remove(P);
  P.Selected := False;
  if FSelected = P then
    FSelected := nil;
  if FAnchor = P then
    FAnchor := nil;
end;

function TPzGrid.HitFolder(X, Y: Integer): TPzFolder;
var
  i, cy: Integer;
  F: TPzFolder;
begin
  Result := nil;
  cy := Y + FScrollY;
  for i := 0 to FShown.Count - 1 do
  begin
    F := TPzFolder(FShown[i]);
    if (cy >= F.Top) and (cy < F.Top + F.Height) then
      Exit(F);
  end;
end;

procedure TPzGrid.Select(P: TPzPhoto; Mode: TPzSelMode);
var
  A, B, Q: TPzPhoto;
  guard: Integer;
begin
  if P = nil then
    Exit;
  case Mode of
    smReplace:
    begin
      ClearSelection;
      P.Selected := True;
      FSel.Add(P);
      FAnchor := P;
    end;
    smToggle:
    begin
      P.Selected := not P.Selected;
      if P.Selected then
        FSel.Add(P)
      else
        FSel.Remove(P);
      FAnchor := P;
    end;
    smRange:
    begin
      if (FAnchor = nil) or not IsShown(FAnchor) then
        FAnchor := P;
      ClearSelection;
      A := FAnchor;
      B := P;
      if OrderKey(A) > OrderKey(B) then
      begin
        A := P;
        B := FAnchor;
      end;
      Q := A;
      guard := 0;
      while (Q <> nil) and (guard < 1000000) do
      begin
        Q.Selected := True;
        FSel.Add(Q);
        if Q = B then
          Break;
        Q := NextPhoto(Q, 1);
        Inc(guard);
      end;
    end;
  end;
  FSelected := P;
  Invalidate;
  if Assigned(FOnSelect) then
    FOnSelect(Self, P);
end;

procedure TPzGrid.SelectAllInFolder(F: TPzFolder);
var
  k: Integer;
begin
  if F = nil then
    Exit;
  ClearSelection;
  for k := 0 to F.Count - 1 do
    if IsShown(F.Photo(k)) then
    begin
      F.Photo(k).Selected := True;
      FSel.Add(F.Photo(k));
    end;
  Invalidate;
  if Assigned(FOnSelect) then
    FOnSelect(Self, FSelected);
end;

procedure TPzGrid.SelectionList(L: TList);
var
  i: Integer;
begin
  L.Clear;
  for i := 0 to FSel.Count - 1 do
    L.Add(FSel[i]);
end;

procedure TPzGrid.SetFolderIcon(B: TBitmap);
begin
  FFolderIcon.Free;
  FFolderIcon := B;
end;

procedure TPzGrid.MouseDown(Button: TMouseButton; Shift: TShiftState; X, Y: Integer);
var
  P: TPzPhoto;
begin
  inherited MouseDown(Button, Shift, X, Y);
  SetFocus;
  P := HitTest(X, Y);
  if P = nil then
    Exit;
  if ssShift in Shift then
    Select(P, smRange)
  else if ssCtrl in Shift then
    Select(P, smToggle)
  else if not P.Selected or (Button = mbLeft) then
    Select(P, smReplace);
end;

procedure TPzGrid.DblClick;
begin
  inherited DblClick;
  if (FSelected <> nil) and Assigned(FOnOpen) then
    FOnOpen(Self, FSelected);
end;

function TPzGrid.DoMouseWheel(Shift: TShiftState; WheelDelta: Integer;
  MousePos: TPoint): Boolean;
begin
  if ssCtrl in Shift then
  begin
    if WheelDelta > 0 then
      ThumbSize := Min(320, ThumbSize + 16)
    else
      ThumbSize := Max(64, ThumbSize - 16);
  end
  else
    SetScrollY(FScrollY - WheelDelta * FCell div 120);
  Result := True;
end;

function TPzGrid.NextPhoto(P: TPzPhoto; Delta: Integer): TPzPhoto;
var
  fi, k, step: Integer;
  F: TPzFolder;
begin
  Result := nil;
  if P = nil then
    Exit;
  F := P.Folder;
  fi := FShown.IndexOf(F);
  if fi < 0 then
    Exit;
  k := P.Index;
  step := Sign(Delta);
  Delta := Abs(Delta);
  while Delta > 0 do
  begin
    Inc(k, step);
    while (k < 0) or (k >= F.Count) do
    begin
      Inc(fi, step);
      if (fi < 0) or (fi >= FShown.Count) then
        Exit;
      F := TPzFolder(FShown[fi]);
      if step > 0 then k := 0
      else
        k := F.Count - 1;
    end;
    if IsShown(F.Photo(k)) then
      Dec(Delta);
  end;
  Result := F.Photo(k);
end;

procedure TPzGrid.KeyDown(var Key: Word; Shift: TShiftState);
var
  N: TPzPhoto;
begin
  N := nil;
  case Key of
    VK_RIGHT: N := NextPhoto(FSelected, 1);
    VK_LEFT: N := NextPhoto(FSelected, -1);
    VK_DOWN: N := NextPhoto(FSelected, FCols);
    VK_UP: N := NextPhoto(FSelected, -FCols);
    VK_NEXT: SetScrollY(FScrollY + ClientHeight - FCell);
    VK_PRIOR: SetScrollY(FScrollY - ClientHeight + FCell);
    VK_HOME: SetScrollY(0);
    VK_END: SetScrollY(FTotalH);
    VK_RETURN:
      if (FSelected <> nil) and Assigned(FOnOpen) then
        FOnOpen(Self, FSelected);
    VK_A:
      if ssCtrl in Shift then
      begin
        if FSelected <> nil then
          SelectAllInFolder(FSelected.Folder);
      end
      else
      begin
        inherited KeyDown(Key, Shift);
        Exit;
      end;
    else
      inherited KeyDown(Key, Shift);
      Exit;
  end;
  if N <> nil then
  begin
    if ssShift in Shift then
      Select(N, smRange)
    else
      Select(N);
    EnsureVisible(N);
  end;
  Key := 0;
end;

function TPzGrid.VisibleReady(out Total, Ready: Integer): Boolean;
var
  i, k, idx: Integer;
  F: TPzFolder;
  P: TPzPhoto;
  R: TRect;
begin
  Total := 0;
  Ready := 0;
  for i := 0 to FShown.Count - 1 do
  begin
    F := TPzFolder(FShown[i]);
    if F.Top > FScrollY + ClientHeight then
      Break;
    if F.Top + F.Height < FScrollY then
      Continue;
    idx := -1;
    for k := 0 to F.Count - 1 do
    begin
      P := F.Photo(k);
      if not IsShown(P) then
        Continue;
      Inc(idx);
      R := CellRect(F, idx);
      if (R.Bottom <= FScrollY) then
        Continue;
      if R.Top >= FScrollY + ClientHeight then
        Break;
      Inc(Total);
      if P.Failed or (((P.Bmp <> nil) or (P.Pend.px <> nil)) and
        (P.BmpSize = FThumbSize) and (P.BmpEdits = P.EditKey)) then
        Inc(Ready);
    end;
  end;
  Result := Ready = Total;
end;

procedure TPzGrid.ScrollToFolder(F: TPzFolder);
begin
  if F.Visible then
    SetScrollY(F.Top);
end;

procedure TPzGrid.EnsureVisible(P: TPzPhoto);
var
  k, idx: Integer;
  R: TRect;
begin
  if not PhotoVisible(P) then
    Exit;
  idx := 0;
  for k := 0 to P.Index - 1 do
    if IsShown(P.Folder.Photo(k)) then
      Inc(idx);
  R := CellRect(P.Folder, idx);
  if R.Top - CELL_PAD < FScrollY + IfThen(idx < FCols, HEADER_H, 0) then
    SetScrollY(R.Top - CELL_PAD - IfThen(idx < FCols, HEADER_H, 0))
  else if R.Bottom + CELL_PAD > FScrollY + ClientHeight then
    SetScrollY(R.Bottom + CELL_PAD - ClientHeight);
end;

function TPzGrid.TopPhoto: TPzPhoto;
var
  i, k, idx, Want: Integer;
  F: TPzFolder;
begin
  Result := nil;
  for i := 0 to FShown.Count - 1 do
  begin
    F := TPzFolder(FShown[i]);
    if F.Top + F.Height <= FScrollY then
      Continue;
    { its first shown photo of the row at the top (the first, under the header) }
    Want := Max(0, (FScrollY - F.Top - HEADER_H) div Max(1, FCell)) * FCols;
    idx := -1;
    for k := 0 to F.Count - 1 do
      if IsShown(F.Photo(k)) then
      begin
        Inc(idx);
        Result := F.Photo(k);
        if idx >= Want then
          Exit;
      end;
    Exit;
  end;
end;

procedure TPzGrid.ScrollToPhoto(P: TPzPhoto);
var
  idx: Integer;
  R: TRect;
begin
  if (P = nil) or not PhotoVisible(P) then
    Exit;
  idx := ShownIndex(P);
  if idx < FCols then
    SetScrollY(P.Folder.Top) // its folder's header shows too
  else
  begin
    R := CellRect(P.Folder, idx);
    SetScrollY(R.Top - CELL_PAD);
  end;
end;

{ TPzViewer }

constructor TPzViewer.Create(AOwner: TComponent);
begin
  inherited Create(AOwner);
  Color := TColor($161616);
  DoubleBuffered := True;
  TabStop := True;
  FZoomU := 0.5;
  FZoomV := 0.5;
  FHandCursor := crHandPoint;
  FGrabCursor := crSizeAll;
  FTmrTiles := TTimer.Create(Self);
  FTmrTiles.Enabled := False;
  FTmrTiles.Interval := 10;
  FTmrTiles.OnTimer := @TilesTimer;
  FTmrBusy := TTimer.Create(Self);
  FTmrBusy.Enabled := False;
  FTmrBusy.Interval := 60;
  FTmrBusy.OnTimer := @BusyTimer;
  FProgress := -1;
end;

destructor TPzViewer.Destroy;
begin
  ClearZoomImage;
  FBmp.Free;
  inherited Destroy;
end;

const
  ZTILE = 256;      // tile edge at 1:1
  ZMAX_TILES = 200; // ~50 MB of server pixmaps at most
  ZPREFETCH = 2;    // tiles around the view uploaded while idle

function TPzViewer.HasZoomImage: Boolean;
begin
  Result := FZoom100 and (FZImg.px <> nil);
end;

function TPzViewer.ZoomW: Integer;
begin
  if HasZoomImage then
    Result := FZW
  else if FBmp <> nil then
    Result := FBmp.Width
  else
    Result := 0;
end;

function TPzViewer.ZoomH: Integer;
begin
  if HasZoomImage then
    Result := FZH
  else if FBmp <> nil then
    Result := FBmp.Height
  else
    Result := 0;
end;

procedure TPzViewer.ClearTiles;
var
  i: Integer;
begin
  for i := 0 to High(FTiles) do
    FTiles[i].Free;
  FTiles := nil;
  FTileUse := nil;
  FTileCount := 0;
  FTmrTiles.Enabled := False;
end;

procedure TPzViewer.SetZoomPatch(var P: Tpz_image; const R: TRect);
var
  i, tx, ty: Integer;
begin
  pz_free(@FPatch);
  FPatch := P;
  PzInit(P);
  FPatchR := R;
  { the tiles under it are made again }
  for i := 0 to High(FTiles) do
    if FTiles[i] <> nil then
    begin
      tx := i mod FTileCols;
      ty := i div FTileCols;
      if (tx * ZTILE < R.Right) and ((tx + 1) * ZTILE > R.Left) and
        (ty * ZTILE < R.Bottom) and ((ty + 1) * ZTILE > R.Top) then
      begin
        FreeAndNil(FTiles[i]);
        Dec(FTileCount);
      end;
    end;
  Invalidate;
end;

function TPzViewer.HasPatch(const R: TRect): Boolean;
begin
  Result := (FPatch.px <> nil) and (R.Left >= FPatchR.Left) and
    (R.Top >= FPatchR.Top) and (R.Right <= FPatchR.Right) and
    (R.Bottom <= FPatchR.Bottom);
end;

procedure TPzViewer.SetZoomImage(var Img: Tpz_image; LW, LH: Integer);
begin
  ClearTiles;
  pz_free(@FPatch);
  pz_free(@FZImg);
  FZImg := Img;
  Img.px := nil;
  Img.w := 0;
  Img.h := 0;
  FZW := Max(1, LW);
  FZH := Max(1, LH);
  FTileCols := (FZW + ZTILE - 1) div ZTILE;
  FTileRows := (FZH + ZTILE - 1) div ZTILE;
  SetLength(FTiles, FTileCols * FTileRows);
  SetLength(FTileUse, FTileCols * FTileRows);
  Invalidate;
end;

procedure TPzViewer.ClearZoomImage;
begin
  ClearTiles;
  pz_free(@FPatch);
  pz_free(@FZImg);
end;

function TPzViewer.MakeTile(tx, ty: Integer): TBitmap;
var
  x0, y0, w, h, r, sx0, sy0, sw, sh: Integer;
  T, T2: Tpz_image;
  fx, fy: Double;
begin
  x0 := tx * ZTILE;
  y0 := ty * ZTILE;
  w := Min(ZTILE, FZW - x0);
  h := Min(ZTILE, FZH - y0);
  if (FZW = FZImg.w) and (FZH = FZImg.h) then
  begin
    { full resolution: copy the tile's rows out }
    sx0 := x0;
    sy0 := y0;
    sw := w;
    sh := h;
  end
  else
  begin
    { an enlarged preview while the full image decodes }
    fx := FZImg.w / FZW;
    fy := FZImg.h / FZH;
    sx0 := EnsureRange(Floor(x0 * fx), 0, FZImg.w - 1);
    sy0 := EnsureRange(Floor(y0 * fy), 0, FZImg.h - 1);
    sw := EnsureRange(Ceil((x0 + w) * fx) - sx0, 1, FZImg.w - sx0);
    sh := EnsureRange(Ceil((y0 + h) * fy) - sy0, 1, FZImg.h - sy0);
  end;
  PzInit(T);
  if pz_alloc(@T, sw, sh) <> 0 then
    Exit(TBitmap.Create);
  for r := 0 to sh - 1 do
    Move(FZImg.px[PtrUInt(sy0 + r) * PtrUInt(FZImg.w) + PtrUInt(sx0)],
      T.px[PtrUInt(r) * PtrUInt(sw)], sw * 4);
  if (sw <> w) or (sh <> h) then
  begin
    PzInit(T2);
    if pz_resize(@T, w, h, @T2) = 0 then
    begin
      pz_free(@T);
      T := T2;
    end;
  end;
  { the sharper patch over it, where they meet }
  if (FPatch.px <> nil) and (T.w = w) and (T.h = h) then
    for r := Max(y0, FPatchR.Top) to Min(y0 + h, FPatchR.Top + FPatch.h) - 1 do
    begin
      sx0 := Max(x0, FPatchR.Left);
      sw := Min(x0 + w, FPatchR.Left + FPatch.w) - sx0;
      if sw > 0 then
        Move(FPatch.px[PtrUInt(r - FPatchR.Top) * PtrUInt(FPatch.w) +
          PtrUInt(sx0 - FPatchR.Left)],
          T.px[PtrUInt(r - y0) * PtrUInt(w) + PtrUInt(sx0 - x0)], sw * 4);
    end;
  Result := ImageToBitmap(T);
  pz_free(@T);
end;

function TPzViewer.GetTile(tx, ty: Integer): TBitmap;
var
  i, k, Oldest: Integer;
begin
  i := ty * FTileCols + tx;
  Inc(FTileClock);
  FTileUse[i] := FTileClock;
  if FTiles[i] = nil then
  begin
    { keep the server-side memory bounded: drop the least recently used }
    while FTileCount >= ZMAX_TILES do
    begin
      Oldest := -1;
      for k := 0 to High(FTiles) do
        if (FTiles[k] <> nil) and ((Oldest < 0) or (FTileUse[k] < FTileUse[Oldest])) then
          Oldest := k;
      if Oldest < 0 then
        Break;
      FreeAndNil(FTiles[Oldest]);
      Dec(FTileCount);
    end;
    FTiles[i] := MakeTile(tx, ty);
    Inc(FTileCount);
  end;
  Result := FTiles[i];
end;

procedure TPzViewer.VisibleTiles(out tx0, ty0, tx1, ty1: Integer);
var
  R: TRect;
begin
  R := ImageRect;
  tx0 := Max(0, (-R.Left) div ZTILE);
  ty0 := Max(0, (-R.Top) div ZTILE);
  tx1 := Min(FTileCols - 1, (ClientWidth - 1 - R.Left) div ZTILE);
  ty1 := Min(FTileRows - 1, (ClientHeight - 1 - R.Top) div ZTILE);
end;

{ while idle, upload the tiles just outside the view, nearest first, so a
  drag finds them ready }
procedure TPzViewer.TilesTimer(Sender: TObject);
var
  tx0, ty0, tx1, ty1, tx, ty, ring, n: Integer;
begin
  if not HasZoomImage or (FTileCount >= ZMAX_TILES - 8) then
  begin
    FTmrTiles.Enabled := False;
    Exit;
  end;
  VisibleTiles(tx0, ty0, tx1, ty1);
  n := 0;
  for ring := 1 to ZPREFETCH do
    for ty := Max(0, ty0 - ring) to Min(FTileRows - 1, ty1 + ring) do
      for tx := Max(0, tx0 - ring) to Min(FTileCols - 1, tx1 + ring) do
        if (FTiles[ty * FTileCols + tx] = nil) then
        begin
          FTiles[ty * FTileCols + tx] := MakeTile(tx, ty);
          FTileUse[ty * FTileCols + tx] := FTileClock;
          Inc(FTileCount);
          Inc(n);
          if n >= 3 then
            Exit; // a few per tick keeps the UI responsive
        end;
  FTmrTiles.Enabled := False; // all around the view are ready
end;

procedure TPzViewer.SetImage(B: TBitmap);
begin
  FBmp.Free;
  FBmp := B;
  FPlaceholder := nil;
  Invalidate;
end;

procedure TPzViewer.SetPlaceholder(B: TBitmap);
begin
  FreeAndNil(FBmp);
  FPlaceholder := B;
  Invalidate;
end;

procedure TPzViewer.SetMode(M: TPzViewMode);
begin
  FMode := M;
  FHasCrop := False;
  if M = vmPick then
    Cursor := crCross
  else if M = vmCrop then
    Cursor := crCross
  else
    Cursor := crDefault;
  Invalidate;
end;

procedure TPzViewer.SetShowGrid(AValue: Boolean);
begin
  FShowGrid := AValue;
  Invalidate;
end;

procedure TPzViewer.SetZoom100(AValue: Boolean);
begin
  FZoom100 := AValue;
  if not AValue then
    ClearZoomImage;
  FDragging := False;
  if FMode = vmNormal then
    if AValue then
      Cursor := FHandCursor
    else
      Cursor := crDefault;
  Invalidate;
end;

procedure TPzViewer.SetZoomCenter(U, V: Double);
begin
  FZoomU := EnsureRange(U, 0, 1);
  FZoomV := EnsureRange(V, 0, 1);
  Invalidate;
end;

{ a point of the fitted view as a fraction of the photo }
function TPzViewer.FitPointToImage(X, Y: Integer; out U, V: Double): Boolean;
var
  R: TRect;
begin
  R := ImageRect;
  Result := (R.Right > R.Left) and PtInRect(R, Point(X, Y));
  if not Result then
    Exit;
  U := (X - R.Left) / (R.Right - R.Left);
  V := (Y - R.Top) / (R.Bottom - R.Top);
end;

function TPzViewer.ImageRect: TRect;
var
  B: TBitmap;
  s: Double;
  w, h: Integer;
begin
  B := FBmp;
  if B = nil then
    B := FPlaceholder;
  if not HasZoomImage and ((B = nil) or (B.Width = 0)) then
    Exit(Rect(0, 0, 0, 0));
  if FZoom100 and (HasZoomImage or (FBmp <> nil)) then
  begin
    { 1:1, the chosen image point at the centre; never scrolled past an edge }
    w := ZoomW;
    h := ZoomH;
    if w <= ClientWidth then
      Result.Left := (ClientWidth - w) div 2
    else
      Result.Left := EnsureRange(Round(ClientWidth / 2 - FZoomU * w),
        ClientWidth - w, 0);
    if h <= ClientHeight then
      Result.Top := (ClientHeight - h) div 2
    else
      Result.Top := EnsureRange(Round(ClientHeight / 2 - FZoomV * h),
        ClientHeight - h, 0);
  end
  else
  begin
    s := Min((ClientWidth - 8) / B.Width, (ClientHeight - 8) / B.Height);
    if (FBmp <> nil) and (s > 1) then
      s := 1; // never upscale the real image
    w := Round(B.Width * s);
    h := Round(B.Height * s);
    Result.Left := (ClientWidth - w) div 2;
    Result.Top := (ClientHeight - h) div 2;
  end;
  Result.Right := Result.Left + w;
  Result.Bottom := Result.Top + h;
end;

function TPzViewer.ToImage(X, Y: Integer): TPoint;
var
  R: TRect;
begin
  R := ImageRect;
  if (FBmp = nil) or (R.Right = R.Left) then
    Exit(Point(0, 0));
  Result.X := EnsureRange(Round((X - R.Left) * FBmp.Width / (R.Right - R.Left)),
    0, FBmp.Width);
  Result.Y := EnsureRange(Round((Y - R.Top) * FBmp.Height / (R.Bottom - R.Top)),
    0, FBmp.Height);
end;

function TPzViewer.BarRect: TRect;
begin
  if (FBmp = nil) and not HasZoomImage then
    Result := Rect(0, ClientHeight - 3, ClientWidth, ClientHeight)
  else
  begin
    Result := ImageRect;
    if Result.Left < 0 then
      Result.Left := 0;
    if Result.Right > ClientWidth then
      Result.Right := ClientWidth;
    if Result.Bottom > ClientHeight then
      Result.Bottom := ClientHeight;
    Result.Top := Result.Bottom - 3;
  end;
end;

{ only the strip is redrawn: over a remote display a whole repaint is slow }
procedure TPzViewer.InvalidateBar;
var
  R: TRect;
begin
  if not HandleAllocated then
    Exit;
  R := BarRect;
  InvalidateRect(Handle, @R, False);
end;

procedure TPzViewer.SetBusy(ABusy: Boolean; Done: Double);
begin
  if not ABusy then
    Done := -1;
  if (ABusy = FBusy) and (Abs(Done - FProgress) < 0.002) then
    Exit;
  if ABusy or FBusy then
    InvalidateBar;
  FBusy := ABusy;
  FProgress := Min(1.0, Done);
  FTmrBusy.Enabled := FBusy and (FProgress < 0);
end;

procedure TPzViewer.BusyTimer(Sender: TObject);
begin
  FBusyPhase := (FBusyPhase + 1) mod 40;
  InvalidateBar;
end;

procedure TPzViewer.Paint;
var
  C: TCanvas;
  R, CR: TRect;
  B: TBitmap;
  sx, sy: Double;
  gi, tx, ty, tx0, ty0, tx1, ty1: Integer;
begin
  C := Canvas;
  C.Brush.Color := Color;
  C.FillRect(ClientRect);
  B := FBmp;
  if B = nil then
    B := FPlaceholder;
  if HasZoomImage then
  begin
    R := ImageRect;
    VisibleTiles(tx0, ty0, tx1, ty1);
    for ty := ty0 to ty1 do
      for tx := tx0 to tx1 do
        C.Draw(R.Left + tx * ZTILE, R.Top + ty * ZTILE, GetTile(tx, ty));
    FTmrTiles.Enabled := True;
  end
  else if B <> nil then
  begin
    R := ImageRect;
    if (R.Right - R.Left = B.Width) and (R.Bottom - R.Top = B.Height) then
      C.Draw(R.Left, R.Top, B)
    else
      C.StretchDraw(R, B);
  end;
  if (B <> nil) or HasZoomImage then
  begin
    if FShowGrid then
    begin
      { a fine levelling grid while straightening, as Picasa shows }
      C.Pen.Color := TColor($C8C8C8);
      C.Pen.Style := psDot;
      sx := (R.Right - R.Left) / 12;
      sy := (R.Bottom - R.Top) / 8;
      for gi := 1 to 11 do
        C.Line(R.Left + Round(gi * sx), R.Top, R.Left + Round(gi * sx), R.Bottom);
      for gi := 1 to 7 do
        C.Line(R.Left, R.Top + Round(gi * sy), R.Right, R.Top + Round(gi * sy));
      C.Pen.Style := psSolid;
    end;
    if (FMode = vmCrop) and FHasCrop and (FBmp <> nil) then
    begin
      sx := (R.Right - R.Left) / FBmp.Width;
      sy := (R.Bottom - R.Top) / FBmp.Height;
      CR.Left := R.Left + Round(Min(FCropA.X, FCropB.X) * sx);
      CR.Right := R.Left + Round(Max(FCropA.X, FCropB.X) * sx);
      CR.Top := R.Top + Round(Min(FCropA.Y, FCropB.Y) * sy);
      CR.Bottom := R.Top + Round(Max(FCropA.Y, FCropB.Y) * sy);
      { dim outside the crop }
      C.Brush.Style := bsClear;
      C.Pen.Color := clWhite;
      C.Pen.Width := 2;
      C.Rectangle(CR);
      C.Pen.Width := 1;
      C.Pen.Color := TColor($A0A0A0);
      C.Pen.Style := psDot;
      C.Line(CR.Left + (CR.Right - CR.Left) div 3, CR.Top, CR.Left +
        (CR.Right - CR.Left) div 3, CR.Bottom);
      C.Line(CR.Left + 2 * (CR.Right - CR.Left) div 3, CR.Top, CR.Left +
        2 * (CR.Right - CR.Left) div 3, CR.Bottom);
      C.Line(CR.Left, CR.Top + (CR.Bottom - CR.Top) div 3, CR.Right,
        CR.Top + (CR.Bottom - CR.Top) div 3);
      C.Line(CR.Left, CR.Top + 2 * (CR.Bottom - CR.Top) div 3, CR.Right,
        CR.Top + 2 * (CR.Bottom - CR.Top) div 3);
      C.Pen.Style := psSolid;
      C.Brush.Style := bsSolid;
    end;
  end;
  if FBusy then
  begin
    CR := BarRect;
    C.Brush.Style := bsSolid;
    C.Brush.Color := TColor($303030);
    C.FillRect(CR);
    C.Brush.Color := TColor($E8A040);
    if FProgress >= 0 then
      CR.Right := CR.Left + Round((CR.Right - CR.Left) * FProgress)
    else
    begin
      { a quarter-wide segment sliding across, entering and leaving }
      gi := CR.Right - CR.Left;
      tx := CR.Left - gi div 4 + (gi + gi div 4) * FBusyPhase div 40;
      CR.Left := Max(CR.Left, tx);
      CR.Right := Min(CR.Right, tx + gi div 4);
    end;
    if CR.Right > CR.Left then
      C.FillRect(CR);
  end;
  if FInfo <> '' then
  begin
    C.Font.Color := TColor($A0A0A0);
    C.Font.Height := -12;
    C.Brush.Style := bsClear;
    C.TextOut(8, ClientHeight - 20, FInfo);
    C.Brush.Style := bsSolid;
  end;
end;

procedure TPzViewer.MouseDown(Button: TMouseButton; Shift: TShiftState; X, Y: Integer);
var
  R: TRect;
begin
  inherited MouseDown(Button, Shift, X, Y);
  SetFocus;
  if Button <> mbLeft then
    Exit;
  case FMode of
    vmCrop:
    begin
      FCropA := ToImage(X, Y);
      FCropB := FCropA;
      FHasCrop := True;
      FDragging := True;
    end;
    vmPick:
      if ((FBmp <> nil) or HasZoomImage) and Assigned(FOnPick) then
      begin
        R := ImageRect;
        if PtInRect(R, Point(X, Y)) then
          FOnPick(Self, (X - R.Left) / (R.Right - R.Left), (Y - R.Top) /
            (R.Bottom - R.Top));
      end;
    else
      if (ssDouble in Shift) and not FZoom100 then
      begin
        { double-click: 1:1 at the clicked point }
        FIgnoreUp := True;
        if FitPointToImage(X, Y, FStartU, FStartV) and Assigned(FOnZoomAt) then
          FOnZoomAt(Self, FStartU, FStartV);
      end
      else if FZoom100 and (ssDouble in Shift) then
      begin
        { double-click at 1:1: back to the fitted view }
        FIgnoreUp := True;
        FDragging := False;
        Cursor := FHandCursor;
        if Assigned(FOnUnzoom) then
          FOnUnzoom(Self);
      end
      else if FZoom100 then
      begin
        FDragging := True;
        FMoved := False;
        FDragStart := Point(X, Y);
        FStartU := FZoomU;
        FStartV := FZoomV;
        Cursor := FGrabCursor;
      end;
  end;
end;

procedure TPzViewer.MouseMove(Shift: TShiftState; X, Y: Integer);
var
  P: TPoint;
  dx, dy: Integer;
begin
  inherited MouseMove(Shift, X, Y);
  if not FDragging then
    Exit;
  if FMode = vmCrop then
  begin
    P := ToImage(X, Y);
    if FCropAspect > 0 then
    begin
      dx := P.X - FCropA.X;
      dy := P.Y - FCropA.Y;
      if Abs(dx) / FCropAspect > Abs(dy) then
        dy := Sign(dy + Ord(dy = 0)) * Round(Abs(dx) / FCropAspect)
      else
        dx := Sign(dx + Ord(dx = 0)) * Round(Abs(dy) * FCropAspect);
      P := Point(FCropA.X + dx, FCropA.Y + dy);
      P.X := EnsureRange(P.X, 0, FBmp.Width);
      P.Y := EnsureRange(P.Y, 0, FBmp.Height);
    end;
    FCropB := P;
    Invalidate;
  end
  else if FZoom100 and (ZoomW > 0) then
  begin
    if Abs(X - FDragStart.X) + Abs(Y - FDragStart.Y) > 3 then
      FMoved := True;
    { drag the photo: the hand holds the same image point }
    FZoomU := EnsureRange(FStartU - (X - FDragStart.X) / ZoomW, 0, 1);
    FZoomV := EnsureRange(FStartV - (Y - FDragStart.Y) / ZoomH, 0, 1);
    Invalidate;
  end;
end;

procedure TPzViewer.MouseUp(Button: TMouseButton; Shift: TShiftState; X, Y: Integer);
begin
  inherited MouseUp(Button, Shift, X, Y);
  if FIgnoreUp then
  begin
    FIgnoreUp := False;
    FDragging := False;
    Exit;
  end;
  if FDragging and FZoom100 and (FMode = vmNormal) then
  begin
    FDragging := False;
    Cursor := FHandCursor;
    if FMoved and Assigned(FOnPanned) then
      FOnPanned(Self);
    Exit;
  end;
  FDragging := False;
end;

function TPzViewer.DoMouseWheel(Shift: TShiftState; WheelDelta: Integer;
  MousePos: TPoint): Boolean;
begin
  { the wheel walks through the photos, as along the filmstrip }
  if Assigned(FOnWheelNav) and (WheelDelta <> 0) then
    FOnWheelNav(Self, -Sign(WheelDelta));
  Result := True;
end;

function TPzViewer.CropRectNorm(out L, T, R, B: Double): Boolean;
begin
  Result := FHasCrop and (FBmp <> nil) and (Abs(FCropA.X - FCropB.X) > 4) and
    (Abs(FCropA.Y - FCropB.Y) > 4);
  if not Result then
    Exit;
  L := Min(FCropA.X, FCropB.X) / FBmp.Width;
  R := Max(FCropA.X, FCropB.X) / FBmp.Width;
  T := Min(FCropA.Y, FCropB.Y) / FBmp.Height;
  B := Max(FCropA.Y, FCropB.Y) / FBmp.Height;
end;

{ TPzStrip }

constructor TPzStrip.Create(AOwner: TComponent);
begin
  inherited Create(AOwner);
  Color := TColor($1E1E1E);
  DoubleBuffered := True;
  FThumbSize := 160;
end;

function TPzStrip.ItemW: Integer;
begin
  Result := ClientHeight - 8;
end;

procedure TPzStrip.SetCurrent(P: TPzPhoto);
var
  W, X: Integer;
begin
  FCurrent := P;
  if P = nil then
    Exit;
  FFolder := P.Folder;
  W := ItemW + 6;
  X := P.Index * W - FOffset;
  if (X < W) or (X > ClientWidth - 2 * W) then
    FOffset := Max(0, P.Index * W - ClientWidth div 2 + W div 2);
  Invalidate;
end;

procedure TPzStrip.Paint;
var
  C: TCanvas;
  i, X, W, S: Integer;
  P: TPzPhoto;
  R, D: TRect;
  sc: Double;
begin
  C := Canvas;
  C.Brush.Color := Color;
  C.FillRect(ClientRect);
  if FFolder = nil then
    Exit;
  S := ItemW;
  W := S + 6;
  for i := Max(0, FOffset div W) to FFolder.Count - 1 do
  begin
    X := 4 + i * W - FOffset;
    if X > ClientWidth then
      Break;
    P := FFolder.Photo(i);
    PzEnsureBmp(P);
    R := Rect(X, 4, X + S, 4 + S);
    if P = FCurrent then
    begin
      C.Brush.Color := clPzSel;
      C.FillRect(Rect(R.Left - 3, R.Top - 3, R.Right + 3, R.Bottom + 3));
    end;
    if P.Bmp <> nil then
    begin
      sc := Min(S / P.Bmp.Width, S / P.Bmp.Height);
      D := Rect(0, 0, Round(P.Bmp.Width * sc), Round(P.Bmp.Height * sc));
      OffsetRect(D, R.Left + (S - D.Right) div 2, R.Top + (S - D.Bottom) div 2);
      C.StretchDraw(D, P.Bmp);
    end
    else
    begin
      C.Brush.Color := clPzCell;
      C.FillRect(Rect(R.Left + 6, R.Top + 12, R.Right - 6, R.Bottom - 12));
      if (FLib <> nil) and not P.Failed then
      begin
        P.WantEpoch := FLib.Epoch;
        FLib.RequestThumb(P, FThumbSize);
      end;
    end;
    if P.Star then
      DrawStar(C, R.Left + 8, R.Bottom - 8, 5);
    if P.Hidden then
      DrawHiddenMark(C, R.Left + 9, R.Top + 9, 5);
  end;
end;

procedure TPzStrip.MouseDown(Button: TMouseButton; Shift: TShiftState; X, Y: Integer);
var
  i: Integer;
begin
  inherited MouseDown(Button, Shift, X, Y);
  if FFolder = nil then
    Exit;
  i := (X - 4 + FOffset) div (ItemW + 6);
  if (i >= 0) and (i < FFolder.Count) and Assigned(FOnPick) then
    FOnPick(Self, FFolder.Photo(i));
end;

function TPzStrip.DoMouseWheel(Shift: TShiftState; WheelDelta: Integer;
  MousePos: TPoint): Boolean;
begin
  if FFolder <> nil then
    FOffset := EnsureRange(FOffset - WheelDelta, 0,
      Max(0, FFolder.Count * (ItemW + 6) - ClientWidth));
  Invalidate;
  Result := True;
end;

{ TPzTray }

constructor TPzTray.Create(AOwner: TComponent);
begin
  inherited Create(AOwner);
  FPhotos := TList.Create;
  Color := TColor($242424);
  DoubleBuffered := True;
  FThumbSize := 160;
end;

destructor TPzTray.Destroy;
begin
  FPhotos.Free;
  inherited Destroy;
end;

function TPzTray.ItemW: Integer;
begin
  Result := ClientHeight - 10;
end;

procedure TPzTray.SetPhotos(L: TList);
begin
  FPhotos.Assign(L);
  FOffset := EnsureRange(FOffset, 0, Max(0, FPhotos.Count * (ItemW + 4) - ClientWidth));
  Invalidate;
end;

procedure TPzTray.Paint;
var
  C: TCanvas;
  i, X, S: Integer;
  P: TPzPhoto;
  R, D: TRect;
  sc: Double;
begin
  C := Canvas;
  C.Brush.Color := Color;
  C.FillRect(ClientRect);
  S := ItemW;
  if FPhotos.Count = 0 then
  begin
    C.Font.Color := TColor($707070);
    C.Font.Height := -14;
    C.Brush.Style := bsClear;
    C.TextOut((ClientWidth - C.TextWidth('Selection')) div 2,
      (ClientHeight - 16) div 2, 'Selection');
    C.Brush.Style := bsSolid;
    Exit;
  end;
  for i := Max(0, FOffset div (S + 4)) to FPhotos.Count - 1 do
  begin
    X := 5 + i * (S + 4) - FOffset;
    if X > ClientWidth then
      Break;
    P := TPzPhoto(FPhotos[i]);
    PzEnsureBmp(P);
    R := Rect(X, 5, X + S, 5 + S);
    if P.Bmp <> nil then
    begin
      sc := Min(S / P.Bmp.Width, S / P.Bmp.Height);
      D := Rect(0, 0, Round(P.Bmp.Width * sc), Round(P.Bmp.Height * sc));
      OffsetRect(D, R.Left + (S - D.Right) div 2, R.Top + (S - D.Bottom) div 2);
      C.StretchDraw(D, P.Bmp);
    end
    else
    begin
      C.Brush.Color := clPzCell;
      C.FillRect(Rect(R.Left + 4, R.Top + 10, R.Right - 4, R.Bottom - 10));
      if (FLib <> nil) and not P.Failed then
      begin
        P.WantEpoch := FLib.Epoch;
        FLib.RequestThumb(P, FThumbSize);
      end;
    end;
    if P.Held then
    begin
      { held: a green corner mark, like Picasa's pin }
      C.Brush.Color := TColor($50C850);
      C.Pen.Color := TColor($202020);
      C.Ellipse(R.Right - 12, R.Top + 2, R.Right - 2, R.Top + 12);
    end;
    if P.Star then
      DrawStar(C, R.Left + 8, R.Bottom - 8, 5);
  end;
end;

procedure TPzTray.MouseDown(Button: TMouseButton; Shift: TShiftState; X, Y: Integer);
var
  i: Integer;
begin
  inherited MouseDown(Button, Shift, X, Y);
  i := (X - 5 + FOffset) div (ItemW + 4);
  if (i >= 0) and (i < FPhotos.Count) and Assigned(FOnPick) then
    FOnPick(Self, TPzPhoto(FPhotos[i]));
end;

function TPzTray.DoMouseWheel(Shift: TShiftState; WheelDelta: Integer;
  MousePos: TPoint): Boolean;
begin
  FOffset := EnsureRange(FOffset - WheelDelta, 0,
    Max(0, FPhotos.Count * (ItemW + 4) - ClientWidth));
  Invalidate;
  Result := True;
end;

{ TPzHistogram }

constructor TPzHistogram.Create(AOwner: TComponent);
begin
  inherited Create(AOwner);
  FLines := TStringList.Create;
  Color := TColor($262626);
  DoubleBuffered := True;
end;

destructor TPzHistogram.Destroy;
begin
  FLines.Free;
  inherited Destroy;
end;

procedure TPzHistogram.SetHistogram(const H: Tpz_hist);
begin
  FHist := H;
  FHave := True;
  Invalidate;
end;

procedure TPzHistogram.Clear;
begin
  FHave := False;
  FLines.Clear;
  Invalidate;
end;

procedure TPzHistogram.Paint;
const
  Cols: array[0..2] of TColor = (TColor($F07850), TColor($50C850), TColor($5050F0));
  // B, G, R
var
  C: TCanvas;
  R: TRect;
  i, ch, x, h, mx, Y: Integer;
  Pts: array[0..257] of TPoint;
begin
  C := Canvas;
  C.Brush.Color := Color;
  C.FillRect(ClientRect);
  C.Font.Height := -12;
  C.Font.Style := [fsBold];
  C.Font.Color := clPzHeader;
  C.Brush.Style := bsClear;
  C.TextOut(8, 4, 'Histogram & Camera Information');
  C.Font.Style := [];
  R := Rect(8, 24, ClientWidth - 8, 24 + 64);
  C.Pen.Color := TColor($444444);
  C.Brush.Style := bsClear;
  C.Rectangle(R);
  if FHave then
  begin
    mx := 1;
    for ch := 0 to 2 do
      for i := 2 to 253 do // ignore clipped ends when scaling
        mx := Max(mx, FHist[ch][i]);
    for ch := 2 downto 0 do
    begin
      for i := 0 to 255 do
      begin
        x := R.Left + 1 + i * (R.Right - R.Left - 2) div 255;
        h := Min(R.Bottom - R.Top - 2, Round(FHist[ch][i] / mx *
          (R.Bottom - R.Top - 2)));
        Pts[i] := Point(x, R.Bottom - 1 - h);
      end;
      Pts[256] := Point(R.Right - 1, R.Bottom - 1);
      Pts[257] := Point(R.Left + 1, R.Bottom - 1);
      C.Pen.Color := Cols[ch];
      C.Brush.Style := bsClear;
      C.Polyline(Pts, 0, 256);
    end;
  end;
  C.Font.Color := TColor($C8C8C8);
  C.Font.Height := -11;
  Y := R.Bottom + 6;
  for i := 0 to FLines.Count - 1 do
  begin
    C.TextOut(8, Y, FLines[i]);
    Inc(Y, 15);
  end;
  C.Brush.Style := bsSolid;
end;


{ TPzCurveEdit }

constructor TPzCurveEdit.Create(AOwner: TComponent);
begin
  inherited Create(AOwner);
  Color := TColor($262626);
  FDrag := -1;
  Reset;
end;

procedure TPzCurveEdit.Reset;
begin
  SetLength(FX, 2);
  SetLength(FY, 2);
  FX[0] := 0;
  FY[0] := 0;
  FX[1] := 255;
  FY[1] := 255;
  Invalidate;
end;

function TPzCurveEdit.IsIdentity: Boolean;
var
  i: Integer;
begin
  for i := 0 to High(FX) do
    if FX[i] <> FY[i] then
      Exit(False);
  Result := True;
end;

function TPzCurveEdit.GetPoints: string;
var
  i: Integer;
begin
  Result := '';
  if IsIdentity then
    Exit;
  for i := 0 to High(FX) do
  begin
    if Result <> '' then
      Result := Result + '/';
    Result := Result + IntToStr(FX[i]) + ':' + IntToStr(FY[i]);
  end;
end;

procedure TPzCurveEdit.SetPoints(const S: string);
var
  XS, YS: array[0..63] of Single;
  N, i: Integer;
begin
  if (S = '') or not ParseCurve(S, XS, YS, N) then
  begin
    Reset;
    Exit;
  end;
  SetLength(FX, N);
  SetLength(FY, N);
  for i := 0 to N - 1 do
  begin
    FX[i] := Round(XS[i]);
    FY[i] := Round(YS[i]);
  end;
  Invalidate;
end;

{ the box: the client area less a margin of 6 }
function TPzCurveEdit.ToCurve(PX, PY: Integer; out X, Y: Integer): Boolean;
var
  W, H: Integer;
begin
  W := Max(1, ClientWidth - 12);
  H := Max(1, ClientHeight - 12);
  X := Round((PX - 6) * 255 / W);
  Y := Round((ClientHeight - 6 - PY) * 255 / H);
  Result := (X >= -12) and (X <= 267) and (Y >= -12) and (Y <= 267);
  X := EnsureRange(X, 0, 255);
  Y := EnsureRange(Y, 0, 255);
end;

function TPzCurveEdit.PointAt(PX, PY: Integer): Integer;
var
  i, W, H, sx, sy: Integer;
begin
  W := Max(1, ClientWidth - 12);
  H := Max(1, ClientHeight - 12);
  for i := 0 to High(FX) do
  begin
    sx := 6 + FX[i] * W div 255;
    sy := ClientHeight - 6 - FY[i] * H div 255;
    if (Abs(sx - PX) <= 6) and (Abs(sy - PY) <= 6) then
      Exit(i);
  end;
  Result := -1;
end;

procedure TPzCurveEdit.Changed;
begin
  Invalidate;
  if Assigned(FOnChange) then
    FOnChange(Self);
end;

procedure TPzCurveEdit.Paint;
var
  C: TCanvas;
  W, H, i, x: Integer;
  XS, YS: array[0..63] of Single;
  L: array[0..255] of Byte;
begin
  C := Canvas;
  C.Brush.Color := Color;
  C.FillRect(ClientRect);
  W := Max(1, ClientWidth - 12);
  H := Max(1, ClientHeight - 12);
  C.Pen.Color := TColor($3C3C3C);
  for i := 1 to 3 do
  begin
    C.Line(6 + i * W div 4, 6, 6 + i * W div 4, 6 + H);
    C.Line(6, 6 + i * H div 4, 6 + W, 6 + i * H div 4);
  end;
  C.Pen.Color := TColor($505050);
  C.Brush.Style := bsClear;
  C.Rectangle(6, 6, 6 + W + 1, 6 + H + 1);
  C.Line(6, 6 + H, 6 + W, 6);
  for i := 0 to High(FX) do
  begin
    XS[i] := FX[i];
    YS[i] := FY[i];
  end;
  pz_curve_lut(@XS[0], @YS[0], Length(FX), @L[0]);
  C.Pen.Color := TColor($F0F0F0);
  C.Pen.Width := 2;
  C.MoveTo(6, ClientHeight - 6 - L[0] * H div 255);
  for x := 1 to W do
    C.LineTo(6 + x, ClientHeight - 6 - L[Min(255, x * 255 div W)] * H div 255);
  C.Pen.Width := 1;
  C.Brush.Style := bsSolid;
  C.Brush.Color := TColor($E8A040);
  for i := 0 to High(FX) do
    C.Ellipse(6 + FX[i] * W div 255 - 4, ClientHeight - 6 - FY[i] * H div 255 - 4,
      6 + FX[i] * W div 255 + 5, ClientHeight - 6 - FY[i] * H div 255 + 5);
end;

procedure TPzCurveEdit.MouseDown(Button: TMouseButton; Shift: TShiftState;
  X, Y: Integer);
var
  i, k, cx, cy: Integer;
begin
  inherited MouseDown(Button, Shift, X, Y);
  if ssDouble in Shift then
    Exit;
  i := PointAt(X, Y);
  if Button = mbRight then
  begin
    if (i > 0) and (i < High(FX)) then
    begin
      for k := i to High(FX) - 1 do
      begin
        FX[k] := FX[k + 1];
        FY[k] := FY[k + 1];
      end;
      SetLength(FX, Length(FX) - 1);
      SetLength(FY, Length(FY) - 1);
      Changed;
    end;
    Exit;
  end;
  if Button <> mbLeft then
    Exit;
  if (i < 0) and ToCurve(X, Y, cx, cy) and (Length(FX) < 16) then
  begin
    { a new point, in x order (not on top of another one) }
    i := 0;
    while (i < Length(FX)) and (FX[i] < cx) do
      Inc(i);
    if (i < Length(FX)) and (FX[i] = cx) then
      Exit;
    SetLength(FX, Length(FX) + 1);
    SetLength(FY, Length(FY) + 1);
    for k := High(FX) downto i + 1 do
    begin
      FX[k] := FX[k - 1];
      FY[k] := FY[k - 1];
    end;
    FX[i] := cx;
    FY[i] := cy;
    Changed;
  end;
  FDrag := i;
end;

procedure TPzCurveEdit.MouseMove(Shift: TShiftState; X, Y: Integer);
var
  cx, cy, k: Integer;
  Inside: Boolean;
begin
  inherited MouseMove(Shift, X, Y);
  if (FDrag < 0) or not (ssLeft in Shift) then
    Exit;
  Inside := ToCurve(X, Y, cx, cy);
  { the ends move up and down only; the others stay between their neighbours }
  if FDrag = 0 then
    cx := 0
  else if FDrag = High(FX) then
    cx := 255
  else
  begin
    if not Inside then
    begin
      { dragged out: removed }
      for k := FDrag to High(FX) - 1 do
      begin
        FX[k] := FX[k + 1];
        FY[k] := FY[k + 1];
      end;
      SetLength(FX, Length(FX) - 1);
      SetLength(FY, Length(FY) - 1);
      FDrag := -1;
      Changed;
      Exit;
    end;
    cx := EnsureRange(cx, FX[FDrag - 1] + 1, FX[FDrag + 1] - 1);
  end;
  if (cx = FX[FDrag]) and (cy = FY[FDrag]) then
    Exit;
  FX[FDrag] := cx;
  FY[FDrag] := cy;
  Changed;
end;

procedure TPzCurveEdit.MouseUp(Button: TMouseButton; Shift: TShiftState; X, Y: Integer);
begin
  inherited MouseUp(Button, Shift, X, Y);
  FDrag := -1;
end;

procedure TPzCurveEdit.DblClick;
begin
  inherited DblClick;
  FDrag := -1;
  Reset;
  Changed;
end;

end.
