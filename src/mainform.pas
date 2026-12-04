{ Pizzicato main window: library mode (folder tree + continuous grid) and
  edit mode (Picasa-style Basic Fixes / Tuning / Effects panel, viewer,
  filmstrip). Also hosts the --bench driver. }
unit mainform;

{$mode objfpc}{$H+}

interface

uses
  Classes, SysUtils, Forms, Controls, Graphics, StdCtrls, ExtCtrls, ComCtrls, Dialogs,
  LCLType, LCLIntf, IniFiles, Math, StrUtils, Menus, DateUtils, Clipbrd, LCLProc,
  Buttons, ImgList, gdk2, ctypes, Process,
  pzcorebind, pzini, pzrender, pzlibrary, pzviews, pzicons, pzai,
  pzsearch, pzfaces, pzcaption, pzmodels, pzview3d, md5;

type
  TViewEntry = class
    Photo: TPzPhoto;
    Img: Tpz_image;
    Level: Integer;     // 1 = embedded preview only, 2 = view quality, 3 = full resolution
    BoxW, BoxH: Integer;
    Stamp: Int64;
    destructor Destroy; override;
  end;

  TSliderKind = (skFill, skTilt, skTFill, skTHigh, skTShadow, skTTemp,
    skBright, skContrast,
    skSharpen, skSat, skBoost, skSoft, skVignette, skHDR, skDenoise,
    skDeblur, skLens, skFace, skWBTemp, skWBTint, skVib, skClar, skHaze, skHLR);

  { TMainForm }

  TMainForm = class(TForm)
  private
    Lib: TPzLibrary;
    Settings: TIniFile;
    { library mode }
    PnlTop: TPanel;
    BtnAdd: TBitBtn;
    EdSearch: TEdit;
    ChkStar: TSpeedButton;   // 'starred only' toggle
    ChkHidden: TSpeedButton; // 'show hidden photos' toggle
    ChkSmart: TSpeedButton;  // search by description (CLIP)
    BtnModels: TButton;      // AI Models... (download the models)
    TmrSmart: TTimer;
    ClipIdx: TPzClipIndex;
    ClipText: TPzClipText;
    FDBPath: string;
    FSmartN: Integer;
    { People }
    FaceIdx: TPzFaceIndex;
    FPeople: TList;        // TPzPeopleItems shown under People in the tree
    FPeopleNode: TTreeNode;
    FStarNode: TTreeNode;  // 'Starred' at the top: every starred photo
    FStarMode: Boolean;    // the star filter is on because of it
    FMenuPeople: TPzPeopleItem;
    PmPeople: TPopupMenu;
    MiPeopleName, MiPeopleForget, MiPeopleRemove, MiPeopleSep: TMenuItem;
    FPeopleTick: Integer;
    { scene summaries }
    CapIdx: TPzCaptionIndex;
    FCapSeen: Integer;     // CapIdx.Added when the photos last got captions
    ImgSearch, ImgSize: TImage;
    TabIcons: TImageList;
    FEffNames: TStringList;  // filter name of each effect button, by Tag
    { photo tray (bottom bar), as in Picasa }
    PnlBottom, PnlSummary, PnlBotRight: TPanel;
    LblSummary: TLabel;
    Tray: TPzTray;
    BtnPin, BtnClearSel: TSpeedButton;
    BtnTStar, BtnTRotL, BtnTRotR, BtnTTag, BtnTExport: TBitBtn;
    BtnShowProps, BtnShowTags: TSpeedButton;
    { properties and tags (right panel) }
    PnlRight: TPanel;
    RightPages: TPageControl;
    TabProps, TabTags: TTabSheet;
    LstProps: TListBox;
    EdTag: TEdit;
    BtnAddTag, BtnRemoveTag: TBitBtn;
    LstTags: TListBox;
    FTagNames: TStringList;
    TreeIcons: TImageList;
    Held: TList;             // photos pinned in the tray
    FPropsQueued: Boolean;
    { context menus }
    PmPhoto, PmView, PmFolder: TPopupMenu;
    MiOpen, MiZoom, MiPastePhoto, MiPasteView: TMenuItem;
    MiHidePhoto, MiHideView: TMenuItem;
    MiFSelect, MiFHold, MiFExport, MiFDesc, MiFShow, MiFCopy, MiFRescan: TMenuItem;
    { manual face finding / scene summaries (--autoface off, --autoscene off) }
    MiFaces, MiDescribe, MiAIStop, MiVFaces, MiVDescribe, MiVAIStop: TMenuItem;
    MiFFaces, MiFDescribe, MiFFacesAll, MiFDescribeAll, MiFAIStop, MiFAISep: TMenuItem;
    MiAISep, MiVAISep: TMenuItem;
    FAutoFace, FAutoScene: Boolean;
    FMenuFolder: TPzFolder;
    FEditsClip: string;      // "Copy Edits": a filter chain
    ChkRawPreview: TCheckBox;
    TrkSize: TTrackBar;
    LblStatus: TLabel;
    PnlLibrary: TPanel;
    Tree: TTreeView;
    Splitter: TSplitter;
    Grid: TPzGrid;
    { edit mode }
    PnlEdit: TPanel;
    PnlEditTop: TPanel;
    BtnBack, BtnZoom, BtnUndo, BtnRedo, BtnUndoAll: TBitBtn;
    PnlUndo: TPanel;
    TabBasic, TabTuning, TabEffects, TabAI: TTabSheet;
    MainMenu1: TMainMenu;
    MmStarred, MmHidden, MmRaw, MmSmart, MmModels: TMenuItem;
    LblName: TLabel;
    PnlTools: TPanel;
    Pages: TPageControl;
    Viewer: TPzViewer;
    Strip: TPzStrip;
    Sliders: array[TSliderKind] of TTrackBar;
    CmbAspect: TComboBox;
    BtnCrop, BtnCropApply, BtnCropCancel, BtnPick: TBitBtn;
    Hist: TPzHistogram;
    PnlCaption: TPanel;
    EdCaption: TEdit;
    BtnStraighten: TSpeedButton;
    PnlCropOpts, PnlStraighten: TPanel;
    LblTagsIn: TLabel;
    QuickBtns: array[0..9] of TSpeedButton;
    FQuickTags: TStringList;
    BtnQuickCfg: TSpeedButton;
    Status: TStatusBar;
    TmrIni, TmrStatus: TTimer;
    TmrFull: TTimer;       // decodes full resolution once a photo has been looked at
    FFullReq: TPzPhoto;    // the photo whose full-resolution decode is queued
    { AI: one GPU worker, recent results, the viewer's progress line }
    AIWorker: TPzAIWorker;
    FAICache: TList;       // finished TPzAIJobs, newest last
    FAIDir: string;        // on-disk results, next to the thumbnail DB
    FAIMsg, FBaseInfo: string;
    { the progress bar: some AI step of the shown photo is on the way;
      FAIFrac (of FAIFracTag's job) is its share done, < 0 unknown }
    FAIBusy: Boolean;
    FAIFrac: Double;
    FAIFracTag: Pointer;
    PnlDenoise: TPanel;
    PnlDeblur: TPanel;
    PnlUpscale: TPanel;
    RbSR2, RbSR4, RbSRFast, RbSRSharp: TRadioButton;
    ChkSRFaces: TCheckBox;
    LblUpscale: TLabel;
    PnlFace: TPanel;
    PnlLens: TPanel;
    LblLens: TLabel;
    ChkDenoiseHQ: TCheckBox;
    { Remove: SAM selection, then LaMa }
    PnlRemove: TPanel;
    LblRemove: TLabel;
    FRemoveMode: Boolean;
    FLensMode: Boolean;  // the next click on the photo sets the lens blur's focus
    FWBPick: Boolean;    // the next click on the photo sets the white balance
    CbWB: TComboBox;
    ChkLens: TCheckBox;
    LblLensName: TLabel;
    { the Effects tab's slider effects: a panel each, one open at a time }
    FFxPanel: array[skSharpen..skHDR] of TPanel;
    FTunePanel: array[0..8] of TPanel;
    Curve: TPzCurveEdit;
    { highlight recovery: the raw decoded with headroom, for one photo (at
      half size for the fitted view, full size for 1:1); the entry made from
      it for the current render }
    FHlrLin: Tpz_lin16;
    FHlrKey: string;
    FHlrTmp: TViewEntry;
    FKeyExtra: string;  // added to the AI keys (the image they start from)
    FSam: TPzSam;
    FRmPts: array of Single;
    FRmLab: array of Integer;
    FRmMask: TBytes;
    FRmW, FRmH: Integer;
  private
    procedure AIDone(J: TPzAIJob);
    procedure AIProgress(ATag: Pointer; Done, Total: Integer);
    function AIKey(P: TPzPhoto; K: TPzAIKind; W, H: Integer): string;
    function AIFind(const Key: string): TPzAIJob;
    function AIGet(K: TPzAIKind; const Key: string; const Input: Tpz_image;
      const MaskFile: string = ''): TPzAIJob;
    procedure SetViewerInfo;
    procedure DenoiseTileClick(Sender: TObject);
    procedure DenoiseOffClick(Sender: TObject);
    procedure DenoiseHQClick(Sender: TObject);
    procedure SetDenoise(AOn: Boolean; Amount: Double; HQ: Boolean);
    procedure DeblurTileClick(Sender: TObject);
    procedure DeblurOffClick(Sender: TObject);
    procedure UpscaleTileClick(Sender: TObject);
    procedure UpscaleOffClick(Sender: TObject);
    procedure UpscaleScaleClick(Sender: TObject);
    procedure SetUpscale(AOn: Boolean; Scale: Integer; HQ: Boolean);
    procedure UpscaleDetailClick(Sender: TObject);
    procedure SRFacesClick(Sender: TObject);
    procedure FaceTileClick(Sender: TObject);
    procedure FaceOffClick(Sender: TObject);
    procedure SetFaceRestore(AOn: Boolean; Strength: Double);
    procedure AsShotWB(P: TPzPhoto; out K0, T0: Single);
    procedure SetWB(Mode: Integer; K, T: Single);
    procedure LoadWB(var T: array of Integer);
    procedure WBChange(Sender: TObject);
    procedure WBPickClick(Sender: TObject);
    procedure LensCorrClick(Sender: TObject);
    procedure CurveChange(Sender: TObject);
    procedure ShowFxPanel(K: TSliderKind; Toggle: Boolean);
    procedure FxTileClick(Sender: TObject);
    procedure TuneTileClick(Sender: TObject);
    function FindPhoto(const Path: string): TPzPhoto;
    procedure RestoreView(Data: PtrInt);
    procedure ShowTunePanel(I: Integer; Toggle: Boolean);
    procedure FxRemoveClick(Sender: TObject);
    procedure CurveResetClick(Sender: TObject);
    function HlrEntry(A: TViewEntry; Amount: Double): TViewEntry;
    procedure RenderRegionSR(var Img: Tpz_image; const Chain: TPzChain;
      S: Integer; SRK: TPzAIKind; A: TViewEntry; const Pre: string;
      T0: Double; E: TViewEntry);
    procedure ViewerPanned(Sender: TObject);
    procedure SetHLR(Amount: Double);
    procedure LoadLens;
    procedure SetDeblur(AOn: Boolean; Amount: Double);
    procedure UpdateStarButton;
    procedure LensTileClick(Sender: TObject);
    procedure LensPickClick(Sender: TObject);
    procedure LensOffClick(Sender: TObject);
    procedure SetLensBlur(AOn: Boolean; X, Y, Amount: Double);
    function ViewToCamera(NX, NY: Double; out BX, BY: Double): Boolean;
    procedure RemoveTileClick(Sender: TObject);
    procedure RemoveApplyClick(Sender: TObject);
    procedure RemoveCancelClick(Sender: TObject);
    procedure RemovePick(NX, NY: Double);
    procedure SmartClick(Sender: TObject);
    procedure TmrSmartTimer(Sender: TObject);
    procedure SmartSearch;
    procedure StartClipIndex;
    procedure StartFaceIndex;
    procedure StartCaptionIndex;
    procedure StartBackgroundAI;
    function GetModel(const Bundle, Feature, Why: string): Boolean;
    procedure ModelsClick(Sender: TObject);
    procedure LoadCaptions;
    function PhotoMap: TList;
    procedure RebuildPeople;
    procedure LoadPeopleNames;
    procedure ShowPeople(It: TPzPeopleItem);
    procedure PeopleNameClick(Sender: TObject);
    procedure PeopleRemoveClick(Sender: TObject);
    procedure PeopleForgetClick(Sender: TObject);
    procedure PeopleForgetAllClick(Sender: TObject);
    procedure PeopleChanged;
    procedure ShowStarred;
    procedure UpdateStarCount;
    procedure WritePicasaFaces(const R: TPzFaceRects; const Hash, AName: string);
  private
    { state }
    FEditMode: Boolean;
    Cur: TPzPhoto;
    ViewToken: Integer;
    Cache: TList;
    CacheClock: Int64;
    FUpdatingUI: Boolean;
    FRenderQueued: Boolean;
    FTreeSync: Boolean;
    FTreeDirty: Boolean;
    FDirtyFolders: TList;
    FMergeFolder: TPzFolder;  // where an HDR merge is writing
    FSplatBusy: Boolean;      // a 3-D model is being made
    FSplatBar: TPaintBox;     // its progress, at the right of the top bar
    FSplatPos: Integer;       // that progress, 0..1000
    FSplatStage: string;      // what it is doing
    FSplatPhotos: Integer;    // from how many photos
    FSplatStart: Double;      // when it started (NowSeconds)
    FCurLevel: Integer;        // quality level currently displayed
    FLastRenderMs: Double;
    FOpenT0: Double;
    FFirstFullMs: Double;
    { bench }
    FBench: Boolean;
    FBenchLog: TextFile;
    FBenchLogOpen: Boolean;
    FGenAll: Boolean;
    FOpenFile: string;
    FOpen3D: string;          // a 3-D model given on the command line
    procedure TryOpenFile;
    procedure BuildUI;
    procedure BuildEditPanel;
    procedure BuildBottomBar;
    function AddTile(AParent: TWinControl; const ACaption, AIcon, AHint: string;
      X, Y: Integer; H: TNotifyEvent): TSpeedButton;
    procedure StraightenClick(Sender: TObject);
    procedure ViewerZoomAt(Sender: TObject; NX, NY: Double);
    procedure ViewerUnzoom(Sender: TObject);
    procedure ViewerWheel(Sender: TObject; Delta: Integer);
    procedure MakeCursors;
    function AddMI(AMenu: TPopupMenu; const ACaption, AIcon, AKeys: string;
      H: TNotifyEvent): TMenuItem;
    procedure BuildMenus;
    procedure BuildMainMenu;
    procedure MainMenuOpen(Sender: TObject);
    procedure MenuToggleClick(Sender: TObject);
    procedure MenuToolClick(Sender: TObject);
    procedure MTagsPanelClick(Sender: TObject);
    procedure QuitClick(Sender: TObject);
    procedure HelpKeysClick(Sender: TObject);
    procedure HelpAboutClick(Sender: TObject);
    procedure TargetPhotos(L: TList);
    procedure StarList(L: TList);
    procedure RotateList(L: TList; Delta: Integer);
    procedure GridContextPopup(Sender: TObject; MousePos: TPoint; var Handled: Boolean);
    procedure ViewerContextPopup(Sender: TObject; MousePos: TPoint;
      var Handled: Boolean);
    procedure TreeContextPopup(Sender: TObject; MousePos: TPoint; var Handled: Boolean);
    procedure PopupFolderMenu;
    procedure MOpenClick(Sender: TObject);
    procedure MDefaultAppClick(Sender: TObject);
    procedure MStarClick(Sender: TObject);
    procedure MHideClick(Sender: TObject);
    procedure MDeleteClick(Sender: TObject);
    procedure HiddenChange(Sender: TObject);
    procedure SetHideCaption(Mi: TMenuItem);
    function ShownPos(P: TPzPhoto): Integer;
    procedure DeletePhotos(L: TList);
    procedure MRotRClick(Sender: TObject);
    procedure MRotLClick(Sender: TObject);
    procedure MCopyEditsClick(Sender: TObject);
    procedure MPasteEditsClick(Sender: TObject);
    procedure MUndoAllClick(Sender: TObject);
    procedure MExportClick(Sender: TObject);
    procedure MCopyPathClick(Sender: TObject);
    procedure MShowFileClick(Sender: TObject);
    procedure MSelectAllClick(Sender: TObject);
    procedure MPropsClick(Sender: TObject);
    procedure MZoomClick(Sender: TObject);
    procedure MFSelectClick(Sender: TObject);
    procedure MFHoldClick(Sender: TObject);
    procedure MFExportClick(Sender: TObject);
    procedure MFDescClick(Sender: TObject);
    procedure MFShowClick(Sender: TObject);
    procedure MFCopyClick(Sender: TObject);
    procedure MFRescanClick(Sender: TObject);
    procedure MFExpandClick(Sender: TObject);
    procedure MFCollapseClick(Sender: TObject);
    procedure AIMenuState;
    procedure RequestAI(L: TList; Faces: Boolean);
    procedure MFacesClick(Sender: TObject);
    procedure MDescribeClick(Sender: TObject);
    procedure MFFacesClick(Sender: TObject);
    procedure MFDescribeClick(Sender: TObject);
    procedure MFFacesAllClick(Sender: TObject);
    procedure MFDescribeAllClick(Sender: TObject);
    procedure MAIStopClick(Sender: TObject);
    procedure CaptionKeyPress(Sender: TObject; var Key: Char);
    procedure CaptionExit(Sender: TObject);
    procedure SaveCaption;
    procedure UpdateHistInfo;
    procedure SyncPanelButtons;
    procedure RightPagesChange(Sender: TObject);
    procedure QuickTagClick(Sender: TObject);
    procedure QuickCfgClick(Sender: TObject);
    procedure RefreshQuickTags;
    procedure SaveQuickTags;
    procedure LstTagsKeyDown(Sender: TObject; var Key: Word; Shift: TShiftState);
    procedure BuildRightPanel;
    procedure TrayPhotos(L: TList);
    procedure SelectionChanged;
    procedure UpdateProps;
    procedure QueueProps;
    procedure DoQueuedProps(Data: PtrInt);
    procedure UpdateTags;
    procedure ApplyTag(const ATag: string; AAdd: Boolean);
    procedure PinClick(Sender: TObject);
    procedure ClearSelClick(Sender: TObject);
    procedure TStarClick(Sender: TObject);
    procedure TRotLClick(Sender: TObject);
    procedure TRotRClick(Sender: TObject);
    procedure TTagClick(Sender: TObject);
    procedure ShowPanelClick(Sender: TObject);
    procedure AddTagClick(Sender: TObject);
    procedure RemoveTagClick(Sender: TObject);
    procedure EdTagKeyPress(Sender: TObject; var Key: Char);
    procedure TrayPick(Sender: TObject; P: TPzPhoto);
    procedure PropsDrawItem(Control: TWinControl; Index: Integer;
      ARect: TRect; State: TOwnerDrawState);
    function AddSlider(AParent: TWinControl; const ACaption: string;
      AMin, AMax: Integer; K: TSliderKind; var Y: Integer): TTrackBar;
    function AddButton(AParent: TWinControl; const ACaption: string;
      X, Y, W: Integer; Handler: TNotifyEvent; const AIcon: string = ''): TBitBtn;
    function AddIcon(AParent: TWinControl; const AIcon: string; X, Y: Integer): TImage;
    procedure LibResult(R: TPzResult);
    procedure LibScanDir(Sender: TObject);
    procedure LibScanDone(Sender: TObject);
    procedure RebuildTree;
    procedure TreeChange(Sender: TObject; Node: TTreeNode);
    procedure GridTopFolder(Sender: TObject);
    procedure GridOpen(Sender: TObject; P: TPzPhoto);
    procedure GridSelect(Sender: TObject; P: TPzPhoto);
    procedure StripPick(Sender: TObject; P: TPzPhoto);
    procedure SizeChange(Sender: TObject);
    procedure SearchChange(Sender: TObject);
    procedure StarChange(Sender: TObject);
    procedure RawModeChange(Sender: TObject);
    procedure AddFolderClick(Sender: TObject);
    procedure BackClick(Sender: TObject);
    procedure StarClick(Sender: TObject);
    procedure RotLClick(Sender: TObject);
    procedure RotRClick(Sender: TObject);
    procedure ZoomClick(Sender: TObject);
    procedure ExportClick(Sender: TObject);
    procedure MergeHDRClick(Sender: TObject);
    procedure MergeDone(T: TObject);
    procedure Make3DClick(Sender: TObject);
    procedure Make3DDone(T: TObject);
    procedure ShowSplatProgress(Done, Total, NPhotos: Integer; const Stage: string);
    procedure SplatBarPaint(Sender: TObject);
    procedure ShowSplatStatus;
    procedure SplatTrellisToggled(Sender: TObject);
    procedure View3DClick(Sender: TObject);
    procedure Open3DAsync(Data: PtrInt);
    procedure UndoClick(Sender: TObject);
    procedure RedoClick(Sender: TObject);
    procedure UndoAllClick(Sender: TObject);
    procedure SliderChange(Sender: TObject);
    procedure EffectClick(Sender: TObject);
    procedure CropClick(Sender: TObject);
    procedure CropApplyClick(Sender: TObject);
    procedure CropCancelClick(Sender: TObject);
    procedure AspectChange(Sender: TObject);
    procedure PickClick(Sender: TObject);
    procedure ViewerPick(Sender: TObject; NX, NY: Double);
    procedure TmrIniTimer(Sender: TObject);
    procedure TmrFullTimer(Sender: TObject);
    procedure RequestFull(P: TPzPhoto; Front: Boolean);
    procedure TmrStatusTimer(Sender: TObject);
    procedure FormKeyDown(Sender: TObject; var Key: Word; Shift: TShiftState);
    procedure FormClose(Sender: TObject; var CloseAction: TCloseAction);
    procedure FormShow(Sender: TObject);
    procedure ViewerResize(Sender: TObject);
    procedure SetEditMode(AOn: Boolean);
    function ViewBox(P: TPzPhoto; out W, H: Integer): Boolean;
    function RawFlags: Integer;
    function CacheFind(P: TPzPhoto; MinLevel: Integer): TViewEntry;
    procedure CachePut(R: TPzResult);
    procedure CacheTrim;
    procedure RequestViews(P: TPzPhoto; Front: Boolean);
    procedure ShowPhoto(P: TPzPhoto);
    procedure Navigate(Delta: Integer);
    procedure QueueRender;
    procedure DoQueuedRender(Data: PtrInt);
    procedure RenderCurrent;
    procedure LoadSlidersFromChain;
    { grey out undo / redo when there is nothing to undo or redo }
    procedure UpdateUndoButtons;
    procedure ApplySlider(K: TSliderKind);
    procedure SetLastFilter(const AName: string; const AArgs: array of string);
    procedure AppendFilter(const AName: string; const AArgs: array of string);
    procedure EditsChanged(P: TPzPhoto);
    procedure FlushInis;
    procedure UpdateStatus;
    procedure ToggleStar(P: TPzPhoto);
    procedure RotatePhoto(P: TPzPhoto; Delta: Integer);
    procedure ExportPhotos(L: TList; const Dir: string);
    { bench }
    procedure BLog(const S: string);
    procedure BenchWait(Cond: Integer; TimeoutSec: Double; out Elapsed: Double);
    function BenchCond(Cond: Integer): Boolean;
    procedure RunBench;
    procedure RunGenAll;
    procedure RunBenchAsync(Data: PtrInt);
    procedure StartLogIdle(Data: PtrInt);
    procedure RunGenAllAsync(Data: PtrInt);
    procedure BenchViewer(F: TPzFolder; N: Integer; Dwell: Double);
    procedure BenchEdit(P: TPzPhoto);
    procedure BenchAI(P: TPzPhoto);
    procedure BenchSearch;
  public
    constructor Create(TheOwner: TComponent); override;
    destructor Destroy; override;
  end;

var
  MainFrm: TMainForm;
  PzStartTime: Double;

{ startup timing on stderr when $PZ_STARTLOG is set }
procedure SLog(const S: string);

implementation

const
  { the Tuning tab's tools (its tiles and their panels) }
  TP_WB = 0;
  TP_LIGHT = 1;
  TP_COLOR = 2;
  TP_HLR = 3;
  TP_BC = 4;
  TP_VIB = 5;
  TP_CLAR = 6;
  TP_HAZE = 7;
  TP_CURVE = 8;
  { the Effects tab's slider effects: their chain steps }
  FX_FILTER: array[skSharpen..skHDR] of string = ('unsharp2', 'sat', 'Boost', 'pzsoft',
    'pzvignette', 'pzhdr');
  { AI upscale is shown in the editor up to this size (cropped), in MP }
  PZ_SR_PREVIEW_MP = 3;
  BC_VISIBLE = 1;
  BC_VIEWFULL = 2;
  BC_SCANDONE = 3;
  BC_GENDONE = 4;

function UnixToDateTimeSafe(T: Int64): TDateTime;
begin
  if T <= 0 then
    Result := EncodeDate(1970, 1, 1)
  else
    Result := UnixToDateTime(T);
end;

{ TViewEntry }

destructor TViewEntry.Destroy;
begin
  pz_free(@Img);
  inherited Destroy;
end;

{ TMainForm }

{ a main-thread step that took long enough to stall scrolling ($PZ_STARTLOG) }
procedure SlowLog(const What: string; T0: Double);
begin
  if (NowSeconds - T0) * 1000 >
    StrToIntDef(GetEnvironmentVariable('PZ_SLOW_MS'), 15) then
    SLog(Format('slow on the UI thread: %s %.0f ms', [What, (NowSeconds - T0) * 1000]));
end;

procedure SLog(const S: string);
begin
  if GetEnvironmentVariable('PZ_STARTLOG') <> '' then
  begin
    WriteLn(StdErr, Format('[start %7.1f ms] %s',
      [(NowSeconds - PzStartTime) * 1000, S]));
    Flush(StdErr);
  end;
end;

constructor TMainForm.Create(TheOwner: TComponent);
var
  i: Integer;
  A, DBPath, LogPath: string;
  CfgDir: string;
begin
  SLog('form create');
  inherited CreateNew(TheOwner);
  Cache := TList.Create;
  Held := TList.Create;
  FTagNames := TStringList.Create;
  FQuickTags := TStringList.Create;
  FDirtyFolders := TList.Create;
  CfgDir := GetEnvironmentVariable('HOME') + '/.config/pizzicato';
  ForceDirectories(CfgDir);
  Settings := TIniFile.Create(CfgDir + '/settings.ini');
  { thumbnail cache: $PZ_DB, else $XDG_CACHE_HOME, else ~/.cache (keep it on
    a local disk: SQLite WAL on NFS is slow and unsafe) }
  DBPath := GetEnvironmentVariable('PZ_DB');
  if DBPath = '' then
  begin
    CfgDir := GetEnvironmentVariable('XDG_CACHE_HOME');
    if CfgDir = '' then
      CfgDir := GetEnvironmentVariable('HOME') + '/.cache';
    DBPath := CfgDir + '/pizzicato/library.db';
  end;
  CfgDir := GetEnvironmentVariable('HOME') + '/.config/pizzicato';
  LogPath := '';
  FAutoFace := True;
  FAutoScene := True;
  for i := 1 to ParamCount do
  begin
    A := ParamStr(i);
    { --autoface on|off, --autoscene on|off (also --autoface=off) }
    if (A = '--autoface') or (A = '--autoscene') then
      A := A + '=' + ParamStr(i + 1);
    if (Copy(A, 1, 11) = '--autoface=') or (Copy(A, 1, 12) = '--autoscene=') then
    begin
      if Pos('face', A) > 0 then
        FAutoFace := not SameText(Copy(A, 12, MaxInt), 'off')
      else
        FAutoScene := not SameText(Copy(A, 13, MaxInt), 'off');
    end
    else if A = '--bench' then
      FBench := True
    else if Copy(A, 1, 8) = '--bench=' then
    begin
      FBench := True;
      LogPath := Copy(A, 9, MaxInt);
    end
    else if Copy(A, 1, 6) = '--log=' then
      LogPath := Copy(A, 7, MaxInt)
    else if A = '--gen-all' then
      FGenAll := True
    else if Copy(A, 1, 5) = '--db=' then
      DBPath := Copy(A, 6, MaxInt)
    else if A = '--readonly' then
      PzIniReadOnly := True;
  end;
  if FBench or FGenAll then
    PzIniReadOnly := True; // never touch the user's .picasa.ini while benchmarking
  if LogPath <> '' then
  begin
    AssignFile(FBenchLog, LogPath);
    Rewrite(FBenchLog);
    FBenchLogOpen := True;
  end;
  SLog('settings');
  Lib := TPzLibrary.Create(DBPath);
  SLog('library db open');
  FDBPath := DBPath;
  FAIDir := ExtractFileDir(DBPath) + '/ai';
  FAICache := TList.Create;
  pz_ai_set_cache_dir(PAnsiChar(ExtractFileDir(DBPath) + '/mnn'));
  Lib.OnResult := @LibResult;
  Lib.OnScanDir := @LibScanDir;
  Lib.OnScanDone := @LibScanDone;
  { roots: command line wins, else settings, else ~/Pictures }
  for i := 1 to ParamCount do
  begin
    A := ParamStr(i);
    if (i > 1) and ((ParamStr(i - 1) = '--autoface') or
      (ParamStr(i - 1) = '--autoscene')) then
      Continue; // their on/off
    if (A <> '') and (A[1] <> '-') and DirectoryExists(A) then
      Lib.AddRoot(ExcludeTrailingPathDelimiter(ExpandFileName(A)))
    else if (A <> '') and (A[1] <> '-') and FileExists(A) and
      AnsiMatchText(ExtractFileExt(A), ['.bmsh', '.jmsh']) then
      { a 3-D model: the 3-D viewer, once the window is up }
      FOpen3D := ExpandFileName(A)
    else if (A <> '') and (A[1] <> '-') and FileExists(A) then
    begin
      { a single photo: show its folder and open it in the editor }
      FOpenFile := ExpandFileName(A);
      Lib.AddRoot(ExtractFileDir(FOpenFile));
    end;
  end;
  if Lib.Roots.Count = 0 then
  begin
    Lib.Roots.Delimiter := ';';
    Lib.Roots.StrictDelimiter := True;
    Lib.Roots.DelimitedText := Settings.ReadString('library', 'roots', '');
    for i := Lib.Roots.Count - 1 downto 0 do
      if Lib.Roots[i] = '' then
        Lib.Roots.Delete(i);
    if (Lib.Roots.Count = 0) and DirectoryExists(GetEnvironmentVariable('HOME') +
      '/Pictures') then
      Lib.AddRoot(GetEnvironmentVariable('HOME') + '/Pictures');
  end;
  SLog('roots');
  BuildUI;
  SLog('build ui');
  OnKeyDown := @FormKeyDown;
  OnClose := @FormClose;
  OnShow := @FormShow;
  KeyPreview := True;
  Lib.LoadFromDB;
  SLog(Format('load from db: %d folders', [Lib.Folders.Count]));
  BLog(Format('db-load: %d folders, %d ms since start',
    [Lib.Folders.Count, Round((NowSeconds - PzStartTime) * 1000)]));
  Grid.Lib := Lib;
  Strip.Lib := Lib;
  Lib.StartWorkers(Max(2, Min(16, PzCPUCount)));
  SLog('workers');
end;

destructor TMainForm.Destroy;
var
  i: Integer;
begin
  for i := 0 to Cache.Count - 1 do
    TViewEntry(Cache[i]).Free;
  Cache.Free;
  FDirtyFolders.Free;
  FEffNames.Free;
  Held.Free;
  FTagNames.Free;
  FQuickTags.Free;
  Settings.Free;
  if FBenchLogOpen then
    CloseFile(FBenchLog);
  inherited Destroy;
end;

procedure TMainForm.FormShow(Sender: TObject);
begin
  OnShow := nil;
  SLog('show');
  RebuildTree;
  SLog('tree');
  Grid.Relayout;
  SLog('grid layout');
  { the properties/tags panel as it was left }
  case Settings.ReadInteger('view', 'rightpanel', 0) of
    1: BtnShowProps.Down := True;
    2: BtnShowTags.Down := True;
  end;
  PnlRight.Visible := BtnShowProps.Down or BtnShowTags.Down;
  if BtnShowTags.Down then
    RightPages.ActivePage := TabTags
  else
    RightPages.ActivePage := TabProps;
  SyncPanelButtons;
  SelectionChanged;
  if FGenAll then
    Application.QueueAsyncCall(@RunGenAllAsync, 0)
  else if FBench then
    Application.QueueAsyncCall(@RunBenchAsync, 0)
  else
  begin
    { back where the library was left, unless a photo was asked for }
    if FOpenFile = '' then
      Application.QueueAsyncCall(@RestoreView, 0);
    TryOpenFile;
    if FOpen3D <> '' then
      Application.QueueAsyncCall(@Open3DAsync, 0);
    Lib.StartScan;
    SLog('scan started');
    Lib.QueueBackgroundGen;
    SLog('background gen queued');
    if GetEnvironmentVariable('PZ_STARTLOG') <> '' then
      Application.QueueAsyncCall(@StartLogIdle, 0);
  end;
end;

procedure TMainForm.StartLogIdle(Data: PtrInt);
begin
  SLog('first idle (window up)');
end;

procedure TMainForm.BuildUI;
var
  L: TLabel;
begin
  Caption := 'Pizzicato';
  Width := Settings.ReadInteger('window', 'width', 1500);
  Height := Settings.ReadInteger('window', 'height', 950);
  Position := poScreenCenter;
  Color := clPzBack;

  Status := TStatusBar.Create(Self);
  Status.Parent := Self;
  Status.SimplePanel := True;

  { ---- library mode ---- }
  PnlTop := TPanel.Create(Self);
  PnlTop.Parent := Self;
  PnlTop.Align := alTop;
  PnlTop.Height := 40;
  PnlTop.BevelOuter := bvNone;
  PnlTop.Color := TColor($303030);

  BtnAdd := AddButton(PnlTop, 'Add Folder…', 8, 6, 124, @AddFolderClick, 'addfolder');
  ImgSearch := AddIcon(PnlTop, 'search', 144, 10);
  EdSearch := TEdit.Create(Self);
  EdSearch.Parent := PnlTop;
  EdSearch.SetBounds(168, 7, 190, 26);
  EdSearch.TextHint := 'Search folders, tags, file names';
  EdSearch.OnChange := @SearchChange;
  ChkSmart := TSpeedButton.Create(Self);
  ChkSmart.Parent := PnlTop;
  ChkSmart.SetBounds(360, 6, 32, 28);
  ChkSmart.Hint := 'Smart search: also find photos by what is in them' +
    LineEnding + '("beach at sunset", "birthday cake", ...)';
  ChkSmart.ShowHint := True;
  ChkSmart.GroupIndex := 3;
  ChkSmart.AllowAllUp := True;
  PzSetGlyph(ChkSmart, 'smartsearch');
  ChkSmart.Down := Settings.ReadBool('view', 'smartsearch', True);
  ChkSmart.OnClick := @SmartClick;
  TmrSmart := TTimer.Create(Self);
  TmrSmart.Enabled := False;
  TmrSmart.Interval := 350;
  TmrSmart.OnTimer := @TmrSmartTimer;
  ChkStar := TSpeedButton.Create(Self);
  ChkStar.Parent := PnlTop;
  ChkStar.SetBounds(398, 6, 96, 28);
  ChkStar.Caption := 'Starred';
  ChkStar.Hint := 'Show starred photos only';
  ChkStar.ShowHint := True;
  ChkStar.GroupIndex := 1;
  ChkStar.AllowAllUp := True;
  ChkStar.Spacing := 4;
  PzSetGlyph(ChkStar, 'star');
  ChkStar.OnClick := @StarChange;
  ChkHidden := TSpeedButton.Create(Self);
  ChkHidden.Parent := PnlTop;
  ChkHidden.SetBounds(500, 6, 96, 28);
  ChkHidden.Caption := 'Hidden';
  ChkHidden.Hint := 'Show hidden photos too';
  ChkHidden.ShowHint := True;
  ChkHidden.GroupIndex := 2;
  ChkHidden.AllowAllUp := True;
  ChkHidden.Spacing := 4;
  PzSetGlyph(ChkHidden, 'unhide');
  ChkHidden.Down := Settings.ReadBool('view', 'showhidden', False);
  ChkHidden.OnClick := @HiddenChange;
  ChkRawPreview := TCheckBox.Create(Self);
  ChkRawPreview.Parent := PnlTop;
  ChkRawPreview.SetBounds(608, 10, 200, 22);
  ChkRawPreview.Caption := 'RAW: use camera preview';
  ChkRawPreview.Font.Color := clPzHeader;
  ChkRawPreview.Checked := Settings.ReadBool('view', 'rawpreview', True);
  ChkRawPreview.OnChange := @RawModeChange;
  BtnModels := TButton.Create(Self);
  BtnModels.Parent := PnlTop;
  BtnModels.SetBounds(816, 6, 110, 28);
  BtnModels.Caption := 'AI Models...';
  BtnModels.Hint := 'Download the models the AI tools need';
  BtnModels.ShowHint := True;
  BtnModels.Visible := PzAIAvailable;
  BtnModels.OnClick := @ModelsClick;
  ImgSize := AddIcon(PnlTop, 'thumbsize', 818, 10);
  ImgSize.Hint := 'Thumbnail size';
  ImgSize.ShowHint := True;
  L := nil;
  TrkSize := TTrackBar.Create(Self);
  TrkSize.Parent := PnlTop;
  TrkSize.SetBounds(842, 4, 180, 32);
  TrkSize.Min := 64;
  TrkSize.Max := 320;
  TrkSize.Frequency := 32;
  TrkSize.Position := Settings.ReadInteger('view', 'thumbsize', 160);
  TrkSize.OnChange := @SizeChange;
  TrkSize.TabStop := False;
  LblStatus := TLabel.Create(Self);
  LblStatus.Parent := PnlTop;
  LblStatus.SetBounds(1038, 12, 500, 20);
  LblStatus.Font.Color := clPzSub;

  PnlLibrary := TPanel.Create(Self);
  PnlLibrary.Parent := Self;
  PnlLibrary.Align := alClient;
  PnlLibrary.BevelOuter := bvNone;

  Tree := TTreeView.Create(Self);
  Tree.Parent := PnlLibrary;
  Tree.Align := alLeft;
  { a fixed 20 em: 260 px of a 13 px (10 pt) font at 96 dpi; the form
    scales it to the screen's dpi }
  Tree.Width := 260;
  Tree.ReadOnly := True;
  Tree.BackgroundColor := TColor($2E2E2E);
  Tree.Color := TColor($2E2E2E);
  Tree.Font.Color := clPzHeader;
  Tree.OnChange := @TreeChange;
  Tree.TabStop := False;
  Tree.Options := Tree.Options + [tvoRowSelect] - [tvoShowRoot];
  TreeIcons := TImageList.Create(Self);
  TreeIcons.Width := Max(16, PzIconSize - 4);
  TreeIcons.Height := TreeIcons.Width;
  PzAddToImageList(TreeIcons, 'calendar'); // 0: a year
  PzAddToImageList(TreeIcons, 'folder');   // 1: an album
  PzAddToImageList(TreeIcons, 'people');   // 2: People
  PzAddToImageList(TreeIcons, 'star');     // 3: Starred
  Tree.Images := TreeIcons;

  Splitter := TSplitter.Create(Self);
  Splitter.Parent := PnlLibrary;
  Splitter.Align := alLeft;
  Splitter.Left := Tree.Width + 1;

  Grid := TPzGrid.Create(Self);
  Grid.Parent := PnlLibrary;
  Grid.Align := alClient;
  Grid.ThumbSize := TrkSize.Position;
  Grid.ShowHidden := ChkHidden.Down;
  Grid.OnOpen := @GridOpen;
  Grid.OnSelect := @GridSelect;
  Grid.OnTopFolder := @GridTopFolder;
  Grid.SetFolderIcon(PzIconBitmap('folder', 2 * PzIconSize - 8));

  { ---- edit mode ---- }
  PnlEdit := TPanel.Create(Self);
  PnlEdit.Parent := Self;
  PnlEdit.Align := alClient;
  PnlEdit.BevelOuter := bvNone;
  PnlEdit.Visible := False;
  BuildEditPanel;
  BuildBottomBar;
  BuildRightPanel;
  MakeCursors;
  BuildMenus;
  BuildMainMenu;
  Grid.OnContextPopup := @GridContextPopup;
  Viewer.OnContextPopup := @ViewerContextPopup;
  Tree.OnContextPopup := @TreeContextPopup;

  TmrFull := TTimer.Create(Self);
  TmrFull.Enabled := False;
  TmrFull.Interval := 500;
  TmrFull.OnTimer := @TmrFullTimer;
  TmrIni := TTimer.Create(Self);
  TmrIni.Enabled := False;
  TmrIni.Interval := 1500;
  TmrIni.OnTimer := @TmrIniTimer;
  TmrStatus := TTimer.Create(Self);
  TmrStatus.Interval := 500;
  TmrStatus.OnTimer := @TmrStatusTimer;
end;

function TMainForm.AddButton(AParent: TWinControl; const ACaption: string;
  X, Y, W: Integer; Handler: TNotifyEvent; const AIcon: string): TBitBtn;
begin
  Result := TBitBtn.Create(Self);
  Result.Parent := AParent;
  Result.SetBounds(X, Y, W, 28);
  Result.Caption := ACaption;
  Result.OnClick := Handler;
  Result.TabStop := False;
  if AIcon <> '' then
  begin
    PzSetGlyph(Result, AIcon);
    Result.Spacing := 4;
    Result.Margin := IfThen(ACaption = '', -1, 4);
  end;
end;

function TMainForm.AddIcon(AParent: TWinControl; const AIcon: string;
  X, Y: Integer): TImage;
var
  Bmp: TBitmap;
begin
  Result := TImage.Create(Self);
  Result.Parent := AParent;
  Result.SetBounds(X, Y, PzIconSize, PzIconSize);
  Result.Transparent := True;
  Bmp := PzIconBitmap(AIcon, PzIconSize);
  if Bmp <> nil then
    try
      Result.Picture.Assign(Bmp);
    finally
      Bmp.Free;
    end;
end;

function TMainForm.AddSlider(AParent: TWinControl; const ACaption: string;
  AMin, AMax: Integer; K: TSliderKind; var Y: Integer): TTrackBar;
var
  L: TLabel;
begin
  L := TLabel.Create(Self);
  L.Parent := AParent;
  L.SetBounds(10, Y, 220, 18);
  L.Caption := ACaption;
  Inc(Y, 18);
  Result := TTrackBar.Create(Self);
  Result.Parent := AParent;
  Result.SetBounds(6, Y, 236, 30);
  Result.Min := AMin;
  Result.Max := AMax;
  Result.Frequency := (AMax - AMin) div 10;
  Result.Position := 0;
  Result.Tag := Ord(K);
  Result.OnChange := @SliderChange;
  Result.TabStop := False;
  Result.ShowSelRange := False;
  Sliders[K] := Result;
  Inc(Y, 36);
end;

procedure TMainForm.BuildEditPanel;
var
  TS: TTabSheet;
  Y: Integer;
  B: TBitBtn;
  P, PP: TPanel;
  SB: TScrollBox;
  BtnCropTile: TSpeedButton;

  procedure EffTile(AParent: TWinControl; const Cap, Name, Tip: string; X, YY: Integer);
  var
    BB: TSpeedButton;
  begin
    BB := AddTile(AParent, Cap, Name, Tip, X, YY, @EffectClick);
    BB.Tag := FEffNames.Add(Name);
  end;

  procedure TuneTile(AParent: TWinControl; const Cap, Name, Tip: string;
    X, YY, I: Integer);
  begin
    AddTile(AParent, Cap, Name, Tip, X, YY, @TuneTileClick).Tag := I;
  end;

  function TunePanel(AParent: TWinControl; I, H: Integer): TPanel;
  begin
    Result := TPanel.Create(Self);
    Result.Parent := AParent;
    Result.Align := alTop;
    Result.Top := 3000 + I;
    Result.Height := H;
    Result.BevelOuter := bvNone;
    Result.ParentColor := True;
    Result.Visible := False;
    FTunePanel[I] := Result;
  end;

  procedure FxTile(AParent: TWinControl; const Cap, Name, Tip: string;
    X, YY: Integer; K: TSliderKind);
  begin
    AddTile(AParent, Cap, Name, Tip, X, YY, @FxTileClick).Tag := Ord(K);
  end;

  { an effect's slider and its Remove, hidden until its tile is clicked }
  procedure FxPanel(AParent: TWinControl; const Cap: string; K: TSliderKind);
  var
    PP: TPanel;
    YY: Integer;
  begin
    PP := TPanel.Create(Self);
    PP.Parent := AParent;
    PP.Align := alTop;
    PP.Top := 2000 + Ord(K);
    PP.Height := 106;
    PP.BevelOuter := bvNone;
    PP.ParentColor := True;
    PP.Visible := False;
    YY := 4;
    AddSlider(PP, Cap, 0, 100, K, YY);
    Sliders[K].Hint := 'Drag: how strong';
    Sliders[K].ShowHint := True;
    with AddButton(PP, 'Remove', 150, YY + 6, 94, @FxRemoveClick, 'cancel') do
    begin
      Tag := Ord(K);
      Hint := 'Take this effect off';
    end;
    FFxPanel[K] := PP;
  end;

  procedure Eff(const Cap, Name, Tip: string; X, YY, WW: Integer);
  var
    BB: TBitBtn;
  begin
    { the filter name doubles as the icon name }
    BB := AddButton(TS, Cap, X, YY, WW, @EffectClick, Name);
    BB.Tag := FEffNames.Add(Name);
    BB.Hint := Tip;
  end;

  procedure TabIcon(const AIcon: string);
  begin
    TS.ImageIndex := PzAddToImageList(TabIcons, AIcon);
  end;

begin
  FEffNames := TStringList.Create;
  PnlEditTop := TPanel.Create(Self);
  PnlEditTop.Parent := PnlEdit;
  PnlEditTop.Align := alTop;
  PnlEditTop.Height := 40;
  PnlEditTop.BevelOuter := bvNone;
  PnlEditTop.Color := TColor($303030);
  BtnBack := AddButton(PnlEditTop, 'Library', 8, 6, 100, @BackClick, 'library');
  BtnBack.Hint := 'Back to the library (Esc)';
  { star, rotate, tag, export, 1:1 and undo are on the bottom bar, the
    properties and tags toggles at its right end }
  LblName := TLabel.Create(Self);
  LblName.Parent := PnlEditTop;
  LblName.SetBounds(482, 12, 900, 20);
  LblName.Font.Color := clPzHeader;

  PnlTools := TPanel.Create(Self);
  PnlTools.Parent := PnlEdit;
  PnlTools.Align := alLeft;
  PnlTools.Width := 300; // the four tabs (Basic, Tuning, Effects, AI) side by side
  PnlTools.BevelOuter := bvNone;
  { Picasa's "Histogram & Camera Information" box under the tools }
  Hist := TPzHistogram.Create(Self);
  Hist.Parent := PnlTools;
  Hist.Align := alBottom;
  Hist.Height := 166;
  { undo, redo and undo all between the tools and the histogram }
  PnlUndo := TPanel.Create(Self);
  PnlUndo.Parent := PnlTools;
  PnlUndo.Align := alBottom;
  PnlUndo.Height := 42;
  PnlUndo.Top := Hist.Top - 42;
  PnlUndo.BevelOuter := bvNone;
  PnlUndo.ParentColor := True;
  BtnUndo := AddButton(PnlUndo, 'Undo', 6, 5, 88, @UndoClick, 'undo');
  BtnUndo.Hint := 'Undo the last edit (Ctrl+Z)';
  BtnRedo := AddButton(PnlUndo, 'Redo', 100, 5, 88, @RedoClick, 'redo');
  BtnRedo.Hint := 'Redo (Ctrl+Y)';
  BtnUndoAll := AddButton(PnlUndo, 'Undo All', 194, 5, 100, @UndoAllClick, 'undoall');
  BtnUndoAll.Hint := 'Undo all edits of this photo';
  BtnUndo.Height := 32;
  BtnRedo.Height := 32;
  BtnUndoAll.Height := 32;

  PnlEdit.ShowHint := True;
  TabIcons := TImageList.Create(Self);
  TabIcons.Width := PzIconSize;
  TabIcons.Height := PzIconSize;

  Pages := TPageControl.Create(Self);
  Pages.Parent := PnlTools;
  Pages.Align := alClient;
  Pages.TabStop := False;
  Pages.Images := TabIcons;

  { Basic fixes }
  TS := Pages.AddTabSheet;
  TS.Caption := 'Basic';
  TabIcon('tab_basic');
  { Picasa's Basic Fixes: a grid of tiles, then the options of the active tool }
  P := TPanel.Create(Self);
  P.Parent := TS;
  P.Align := alTop;
  P.Height := 156;
  P.BevelOuter := bvNone;
  P.ParentColor := True;
  BtnCropTile := AddTile(P, 'Crop', 'crop', 'Crop the photo', 4, 4, @CropClick);
  BtnStraighten := AddTile(P, 'Straighten', 'straighten', 'Level a tilted horizon',
    86, 4, @StraightenClick);
  BtnStraighten.GroupIndex := 7;
  BtnStraighten.AllowAllUp := True;
  EffTile(P, 'Feeling Lucky', 'enhance',
    'I''m Feeling Lucky: automatic contrast and colour', 168, 4);
  EffTile(P, 'Auto Contrast', 'autolight', 'Stretch the brightness range', 4, 80);
  EffTile(P, 'Auto Color', 'autocolor', 'Remove a colour cast', 86, 80);
  TabBasic := TS;

  PnlCropOpts := TPanel.Create(Self);
  PnlCropOpts.Parent := TS;
  PnlCropOpts.Align := alTop;
  PnlCropOpts.Top := 1000;
  PnlCropOpts.Height := 76;
  PnlCropOpts.BevelOuter := bvNone;
  PnlCropOpts.ParentColor := True;
  PnlCropOpts.Visible := False;
  CmbAspect := TComboBox.Create(Self);
  CmbAspect.Parent := PnlCropOpts;
  CmbAspect.SetBounds(8, 4, 236, 28);
  CmbAspect.Style := csDropDownList;
  CmbAspect.Items.CommaText :=
    '"Free (drag on the photo)","4:3","3:2","16:9","1:1","5:4","3:4","2:3"';
  CmbAspect.ItemIndex := 0;
  CmbAspect.OnChange := @AspectChange;
  CmbAspect.TabStop := False;
  BtnCropApply := AddButton(PnlCropOpts, 'Apply', 8, 40, 112, @CropApplyClick, 'apply');
  BtnCropApply.Hint := 'Apply the crop (Enter)';
  BtnCropCancel := AddButton(PnlCropOpts, 'Cancel', 128, 40, 116,
    @CropCancelClick, 'cancel');
  BtnCrop := BtnCropApply; // kept for older code paths

  PnlStraighten := TPanel.Create(Self);
  PnlStraighten.Parent := TS;
  PnlStraighten.Align := alTop;
  PnlStraighten.Top := 1100;
  PnlStraighten.Height := 62;
  PnlStraighten.BevelOuter := bvNone;
  PnlStraighten.ParentColor := True;
  PnlStraighten.Visible := False;
  Y := 4;
  AddSlider(PnlStraighten, 'Straighten (drag, the grid helps)', -100, 100, skTilt, Y);

  P := TPanel.Create(Self);
  P.Parent := TS;
  P.Align := alTop;
  P.Top := 1200;
  P.Height := 124;
  P.BevelOuter := bvNone;
  P.ParentColor := True;
  Y := 4;
  AddSlider(P, 'Fill Light', 0, 100, skFill, Y);
  { lens corrections (lensfun): distortion, colour fringes, vignetting }
  ChkLens := TCheckBox.Create(Self);
  ChkLens.Parent := P;
  ChkLens.SetBounds(10, Y, 230, 24);
  ChkLens.Caption := 'Lens corrections';
  ChkLens.Hint := 'Correct the lens'' distortion, colour fringes (lateral CA) and ' +
    'vignetting, from the lensfun database';
  ChkLens.ShowHint := True;
  ChkLens.Font.Color := clPzHeader;
  ChkLens.OnChange := @LensCorrClick;
  LblLensName := TLabel.Create(Self);
  LblLensName.Parent := P;
  LblLensName.SetBounds(30, Y + 24, 250, 32);
  LblLensName.AutoSize := False;
  LblLensName.WordWrap := True;
  LblLensName.Font.Color := clPzSub;
  LblLensName.Font.Height := -11;

  { Tuning }
  TS := Pages.AddTabSheet;
  TS.Caption := 'Tuning';
  TabIcon('tab_tuning');
  TabTuning := TS;
  { scrolls when the window is too short for all of it }
  SB := TScrollBox.Create(Self);
  SB.Parent := TS;
  SB.Align := alClient;
  SB.BorderStyle := bsNone;
  SB.HorzScrollBar.Visible := False;
  SB.VertScrollBar.Tracking := True;
  SB.ParentColor := True;
  { the tuning tools as tiles; each opens its controls under them (one at
    a time) }
  P := TPanel.Create(Self);
  P.Parent := SB;
  P.Align := alTop;
  P.Height := 234;
  P.BevelOuter := bvNone;
  P.ParentColor := True;
  TuneTile(P, 'White Bal.', 'tune_wb',
    'White balance: presets, temperature and tint, a picker',
    4, 4, TP_WB);
  TuneTile(P, 'Light', 'tune_light', 'Fill light, highlights and shadows', 86,
    4, TP_LIGHT);
  TuneTile(P, 'Color', 'tune_color', 'Colour temperature and the neutral colour picker',
    168, 4, TP_COLOR);
  TuneTile(P, 'Recover', 'tune_recover',
    'Highlight recovery: bring back what was blown out (raw photos)', 4, 80, TP_HLR);
  TuneTile(P, 'Contrast', 'tune_bc', 'Brightness and contrast', 86, 80, TP_BC);
  TuneTile(P, 'Vibrance', 'tune_vibrance',
    'Saturation where colour is weak; skin tones are spared', 168, 80, TP_VIB);
  TuneTile(P, 'Clarity', 'tune_clarity',
    'Local contrast in the midtones: texture and crispness',
    4, 156, TP_CLAR);
  TuneTile(P, 'Dehaze', 'tune_dehaze',
    'Take out haze and mist; below 0 adds it', 86, 156,
    TP_HAZE);
  TuneTile(P, 'Curve', 'tune_curve', 'A tone curve', 168, 156, TP_CURVE);

  { white balance: as shot, auto, the usual presets (raw photos) or a
    temperature and tint; a picker for something neutral }
  PP := TunePanel(SB, TP_WB, 150);
  Y := 4;
  with TLabel.Create(Self) do
  begin
    Parent := PP;
    SetBounds(10, Y + 4, 100, 18);
    Caption := 'White Balance';
  end;
  CbWB := TComboBox.Create(Self);
  CbWB.Parent := PP;
  CbWB.Style := csDropDownList;
  CbWB.SetBounds(116, Y, 94, 26);
  CbWB.OnChange := @WBChange;
  with AddButton(PP, '', 214, Y - 1, 32, @WBPickClick, 'picker') do
    Hint := 'White balance: click something that should be grey or white';
  Inc(Y, 34);
  AddSlider(PP, 'Temperature (K)', 2000, 25000, skWBTemp, Y);
  AddSlider(PP, 'Tint (- green, + magenta)', -150, 150, skWBTint, Y);

  PP := TunePanel(SB, TP_LIGHT, 170);
  Y := 4;
  AddSlider(PP, 'Fill Light', 0, 100, skTFill, Y);
  AddSlider(PP, 'Highlights', 0, 100, skTHigh, Y);
  AddSlider(PP, 'Shadows', 0, 100, skTShadow, Y);

  PP := TunePanel(SB, TP_COLOR, 104);
  Y := 4;
  AddSlider(PP, 'Color Temperature', -100, 100, skTTemp, Y);
  BtnPick := AddButton(PP, 'Neutral Color Picker', 8, Y, 236, @PickClick, 'picker');
  BtnPick.Hint := 'Click something that should be grey or white';

  PP := TunePanel(SB, TP_HLR, 64);
  Y := 4;
  AddSlider(PP, 'Highlight Recovery (raw)', 0, 100, skHLR, Y);
  Sliders[skHLR].Hint := 'Bring back what was blown out, from the raw''s headroom ' +
    '(raw photos only)';
  Sliders[skHLR].ShowHint := True;

  PP := TunePanel(SB, TP_BC, 116);
  Y := 4;
  AddSlider(PP, 'Brightness', -100, 100, skBright, Y);
  AddSlider(PP, 'Contrast', -100, 100, skContrast, Y);

  PP := TunePanel(SB, TP_VIB, 64);
  Y := 4;
  AddSlider(PP, 'Vibrance', -100, 100, skVib, Y);
  Sliders[skVib].Hint := 'Saturation where colour is weak; skin tones are spared';
  Sliders[skVib].ShowHint := True;

  PP := TunePanel(SB, TP_CLAR, 64);
  Y := 4;
  AddSlider(PP, 'Clarity', -100, 100, skClar, Y);
  Sliders[skClar].Hint := 'Local contrast in the midtones: texture and crispness';
  Sliders[skClar].ShowHint := True;

  PP := TunePanel(SB, TP_HAZE, 64);
  Y := 4;
  AddSlider(PP, 'Dehaze', -100, 100, skHaze, Y);
  Sliders[skHaze].Hint :=
    'Take out haze and mist (the dark channel prior); below 0 adds it';
  Sliders[skHaze].ShowHint := True;

  { the tone curve }
  PP := TunePanel(SB, TP_CURVE, 244);
  Y := 4;
  with TLabel.Create(Self) do
  begin
    Parent := PP;
    SetBounds(10, Y + 4, 150, 18);
    Caption := 'Tone Curve';
  end;
  with AddButton(PP, 'Reset', 150, Y, 94, @CurveResetClick, 'cancel') do
    Hint := 'A straight line again (also: double-click the curve)';
  Inc(Y, 32);
  Curve := TPzCurveEdit.Create(Self);
  Curve.Parent := PP;
  Curve.SetBounds(8, Y, 236, 200);
  Curve.Hint :=
    'Click to add a point, drag to move it, drag it out (or right-click) to remove it';
  Curve.ShowHint := True;
  Curve.OnChange := @CurveChange;

  { Effects }
  TS := Pages.AddTabSheet;
  TS.Caption := 'Effects';
  TabIcon('tab_effects');
  TabEffects := TS;
  { the effects scroll when the window is too short for all the sliders }
  SB := TScrollBox.Create(Self);
  SB.Parent := TS;
  SB.Align := alClient;
  SB.BorderStyle := bsNone;
  SB.HorzScrollBar.Visible := False;
  SB.VertScrollBar.Tracking := True;
  SB.ParentColor := True;
  { the effects as tiles: the first row applies at once, the others open
    their slider underneath (one at a time) }
  P := TPanel.Create(Self);
  P.Parent := SB;
  P.Align := alTop;
  P.Height := 234;
  P.BevelOuter := bvNone;
  P.ParentColor := True;
  EffTile(P, 'B && W', 'bw', 'Convert to black and white', 4, 4);
  EffTile(P, 'Sepia', 'sepia', 'Old-photo brown tone', 86, 4);
  EffTile(P, 'Warmify', 'warm', 'Warmer colours', 168, 4);
  FxTile(P, 'HDR', 'fx_hdr',
    'An HDR look from one photo: shadows up, highlights down, local detail kept',
    4, 80, skHDR);
  FxTile(P, 'Sharpen', 'fx_sharpen', 'Crisper edges and detail', 86, 80, skSharpen);
  FxTile(P, 'Saturation', 'fx_saturation', 'Stronger colours', 168, 80, skSat);
  FxTile(P, 'Boost', 'fx_boost', 'More contrast and colour at once', 4, 156, skBoost);
  FxTile(P, 'Soft Focus', 'fx_softfocus', 'A dreamy glow, sharp in the middle',
    86, 156, skSoft);
  FxTile(P, 'Vignette', 'fx_vignette', 'Darker corners, to draw the eye in', 168, 156,
    skVignette);
  FxPanel(SB, 'HDR', skHDR);
  FxPanel(SB, 'Sharpen', skSharpen);
  FxPanel(SB, 'Saturation', skSat);
  FxPanel(SB, 'Boost', skBoost);
  FxPanel(SB, 'Soft Focus', skSoft);
  FxPanel(SB, 'Vignette', skVignette);

  { AI: the neural-network tools (GPU), each with its options under the tiles }
  TS := Pages.AddTabSheet;
  TS.Caption := 'AI';
  TabIcon('tab_ai');
  TabAI := TS;
  P := TPanel.Create(Self);
  P.Parent := TS;
  P.Align := alTop;
  P.Height := 156;
  P.BevelOuter := bvNone;
  P.ParentColor := True;
  AddTile(P, 'Denoise', 'denoise', 'Remove noise with a neural network (GPU)',
    4, 4, @DenoiseTileClick);
  AddTile(P, 'Deblur', 'deblur',
    'Sharpen camera shake and motion blur with a neural network (GPU)',
    86, 4, @DeblurTileClick);
  AddTile(P, 'Lens Blur', 'lensblur',
    'Blur by depth, like a wide aperture: click where the photo should stay sharp',
    168, 4, @LensTileClick);
  AddTile(P, 'Remove', 'remove', 'Remove a person or a thing: click it, then Remove',
    4, 80, @RemoveTileClick);
  AddTile(P, 'Upscale', 'upscale',
    'Enlarge 2x or 4x with a neural network (GPU): for small photos and tight crops',
    86, 80, @UpscaleTileClick);
  AddTile(P, 'Faces', 'facerestore',
    'Restore faces with a neural network (GFPGAN): eyes, skin and hair of small or soft faces',
    168, 80, @FaceTileClick);

  PnlRemove := TPanel.Create(Self);
  PnlRemove.Parent := TS;
  PnlRemove.Align := alTop;
  PnlRemove.Top := 1000;
  PnlRemove.Height := 100;
  PnlRemove.BevelOuter := bvNone;
  PnlRemove.ParentColor := True;
  PnlRemove.Visible := False;
  LblRemove := TLabel.Create(Self);
  LblRemove.Parent := PnlRemove;
  LblRemove.SetBounds(8, 4, 236, 50);
  LblRemove.WordWrap := True;
  LblRemove.AutoSize := False;
  LblRemove.Font.Color := clPzHeader;
  AddButton(PnlRemove, 'Remove', 8, 58, 112, @RemoveApplyClick, 'remove').Hint :=
    'Remove what is selected (red)';
  AddButton(PnlRemove, 'Cancel', 128, 58, 116, @RemoveCancelClick, 'cancel');

  PnlDenoise := TPanel.Create(Self);
  PnlDenoise.Parent := TS;
  PnlDenoise.Align := alTop;
  PnlDenoise.Top := 1050;
  PnlDenoise.Height := 92;
  PnlDenoise.BevelOuter := bvNone;
  PnlDenoise.ParentColor := True;
  PnlDenoise.Visible := False;
  Y := 4;
  AddSlider(PnlDenoise, 'AI Denoise strength', 0, 100, skDenoise, Y);
  ChkDenoiseHQ := TCheckBox.Create(Self);
  ChkDenoiseHQ.Parent := PnlDenoise;
  ChkDenoiseHQ.SetBounds(10, Y - 2, 140, 24);
  ChkDenoiseHQ.Caption := 'High quality';
  ChkDenoiseHQ.Hint := 'SCUNet instead of NAFNet: a little better, about 3x slower';
  ChkDenoiseHQ.ShowHint := True;
  ChkDenoiseHQ.Font.Color := clPzHeader;
  ChkDenoiseHQ.OnChange := @DenoiseHQClick;
  with AddButton(PnlDenoise, 'Remove', 150, Y - 2, 94, @DenoiseOffClick, 'cancel') do
    Hint := 'Take the AI denoise off';

  PnlDeblur := TPanel.Create(Self);
  PnlDeblur.Parent := TS;
  PnlDeblur.Align := alTop;
  PnlDeblur.Top := 1060;
  PnlDeblur.Height := 92;
  PnlDeblur.BevelOuter := bvNone;
  PnlDeblur.ParentColor := True;
  PnlDeblur.Visible := False;
  Y := 4;
  AddSlider(PnlDeblur, 'AI Deblur strength', 0, 100, skDeblur, Y);
  with AddButton(PnlDeblur, 'Remove', 150, Y - 2, 94, @DeblurOffClick, 'cancel') do
    Hint := 'Take the AI deblur off';

  PnlUpscale := TPanel.Create(Self);
  PnlUpscale.Parent := TS;
  PnlUpscale.Align := alTop;
  PnlUpscale.Top := 1065;
  PnlUpscale.Height := 156;
  PnlUpscale.BevelOuter := bvNone;
  PnlUpscale.ParentColor := True;
  PnlUpscale.Visible := False;
  LblUpscale := TLabel.Create(Self);
  LblUpscale.Parent := PnlUpscale;
  LblUpscale.SetBounds(8, 4, 280, 20);
  LblUpscale.AutoSize := False;
  LblUpscale.Font.Color := clPzHeader;
  LblUpscale.Caption := 'AI Upscale';
  RbSR2 := TRadioButton.Create(Self);
  RbSR2.Parent := PnlUpscale;
  RbSR2.SetBounds(10, 28, 64, 24);
  RbSR2.Caption := '2x';
  RbSR2.Font.Color := clPzHeader;
  RbSR2.OnClick := @UpscaleScaleClick;
  RbSR4 := TRadioButton.Create(Self);
  RbSR4.Parent := PnlUpscale;
  RbSR4.SetBounds(80, 28, 64, 24);
  RbSR4.Caption := '4x';
  RbSR4.Font.Color := clPzHeader;
  RbSR4.OnClick := @UpscaleScaleClick;
  with AddButton(PnlUpscale, 'Remove', 150, 26, 94, @UpscaleOffClick, 'cancel') do
    Hint := 'Take the AI upscale off';
  { the detail: its own panel, so its radio buttons are a group of their own }
  P := TPanel.Create(Self);
  P.Parent := PnlUpscale;
  P.SetBounds(0, 54, 290, 26);
  P.BevelOuter := bvNone;
  P.ParentColor := True;
  RbSRFast := TRadioButton.Create(Self);
  RbSRFast.Parent := P;
  RbSRFast.SetBounds(10, 1, 70, 24);
  RbSRFast.Caption := 'Fast';
  RbSRFast.Hint := 'Real-ESRGAN general-x4v3: quick, a little soft';
  RbSRFast.ShowHint := True;
  RbSRFast.Font.Color := clPzHeader;
  RbSRFast.OnClick := @UpscaleDetailClick;
  RbSRSharp := TRadioButton.Create(Self);
  RbSRSharp.Parent := P;
  RbSRSharp.SetBounds(80, 1, 140, 24);
  RbSRSharp.Caption := 'Sharp detail';
  RbSRSharp.Hint := 'Real-ESRGAN x4plus: crisper hair, fabric and edges, about 5x slower';
  RbSRSharp.ShowHint := True;
  RbSRSharp.Font.Color := clPzHeader;
  RbSRSharp.OnClick := @UpscaleDetailClick;
  ChkSRFaces := TCheckBox.Create(Self);
  ChkSRFaces.Parent := PnlUpscale;
  ChkSRFaces.SetBounds(10, 82, 200, 24);
  ChkSRFaces.Caption := 'Restore faces';
  ChkSRFaces.Hint :=
    'GFPGAN on each face after the upscale (strength under the Faces tool)';
  ChkSRFaces.ShowHint := True;
  ChkSRFaces.Font.Color := clPzHeader;
  ChkSRFaces.OnChange := @SRFacesClick;
  with TLabel.Create(Self) do
  begin
    Parent := PnlUpscale;
    SetBounds(8, 110, 280, 40);
    AutoSize := False;
    WordWrap := True;
    Font.Color := clPzHeader;
    Font.Height := -11;
    Caption := Format('After the crop; shown here up to %d MP, always in the export.',
      [PZ_SR_PREVIEW_MP]);
  end;

  PnlFace := TPanel.Create(Self);
  PnlFace.Parent := TS;
  PnlFace.Align := alTop;
  PnlFace.Top := 1067;
  PnlFace.Height := 112;
  PnlFace.BevelOuter := bvNone;
  PnlFace.ParentColor := True;
  PnlFace.Visible := False;
  Y := 4;
  AddSlider(PnlFace, 'AI Face Restore strength', 0, 100, skFace, Y);
  with AddButton(PnlFace, 'Remove', 150, Y - 2, 94, @FaceOffClick, 'cancel') do
    Hint := 'Take the face restore off';
  with TLabel.Create(Self) do
  begin
    Parent := PnlFace;
    SetBounds(8, Y + 32, 280, 40);
    AutoSize := False;
    WordWrap := True;
    Font.Color := clPzHeader;
    Font.Height := -11;
    Caption :=
      'It redraws faces from a model of faces: check that they still look like themselves.';
  end;

  PnlLens := TPanel.Create(Self);
  PnlLens.Parent := TS;
  PnlLens.Align := alTop;
  PnlLens.Top := 1070;
  PnlLens.Height := 116;
  PnlLens.BevelOuter := bvNone;
  PnlLens.ParentColor := True;
  PnlLens.Visible := False;
  LblLens := TLabel.Create(Self);
  LblLens.Parent := PnlLens;
  LblLens.SetBounds(8, 4, 236, 20);
  LblLens.AutoSize := False;
  LblLens.Font.Color := clPzHeader;
  Y := 26;
  AddSlider(PnlLens, 'AI Lens Blur amount', 0, 100, skLens, Y);
  with AddButton(PnlLens, 'Pick focus', 8, Y - 2, 134, @LensPickClick, 'picker') do
    Hint := 'Then click the photo where it should stay sharp';
  with AddButton(PnlLens, 'Remove', 150, Y - 2, 94, @LensOffClick, 'cancel') do
    Hint := 'Take the AI lens blur off';



  Strip := TPzStrip.Create(Self);
  Strip.Parent := PnlEdit;
  Strip.Align := alBottom;
  Strip.Height := 68;
  Strip.OnPick := @StripPick;

  { Picasa's caption line under the photo }
  PnlCaption := TPanel.Create(Self);
  PnlCaption.Parent := PnlEdit;
  PnlCaption.Align := alBottom;
  PnlCaption.Height := 32;
  PnlCaption.Top := Strip.Top - 1;
  PnlCaption.BevelOuter := bvNone;
  PnlCaption.Color := TColor($1C1C1C);
  EdCaption := TEdit.Create(Self);
  EdCaption.Parent := PnlCaption;
  EdCaption.Align := alClient;
  EdCaption.BorderSpacing.Around := 3;
  EdCaption.Alignment := taCenter;
  EdCaption.TextHint := 'Make a caption!';
  EdCaption.OnKeyPress := @CaptionKeyPress;
  EdCaption.OnExit := @CaptionExit;

  Viewer := TPzViewer.Create(Self);
  Viewer.Parent := PnlEdit;
  Viewer.Align := alClient;
  Viewer.OnPick := @ViewerPick;
  Viewer.OnZoomAt := @ViewerZoomAt;
  Viewer.OnUnzoom := @ViewerUnzoom;
  Viewer.OnPanned := @ViewerPanned;
  Viewer.OnWheelNav := @ViewerWheel;
  Viewer.OnResize := @ViewerResize;
  B := nil;
  if B = nil then;
end;

{ ---------------- library events ---------------- }

procedure TMainForm.LibResult(R: TPzResult);
begin
  case R.Kind of
    jkThumb:
      if R.OK and (R.Img.px <> nil) then
      begin
        R.Photo.BmpSize := R.Size;
        R.Photo.BmpEdits := R.Edits + '|' + IntToStr(R.Rotate);
        Grid.ThumbArrived(R.Photo, R.Img); // takes R.Img
        if FEditMode then
        begin
          Strip.Invalidate;
          if (R.Photo = Cur) and (FCurLevel = 0) then
            Viewer.SetPlaceholder(R.Photo.Bmp);
        end;
      end;
    jkView:
    begin
      if R.Flags and PZ_PREVIEW_ONLY = 0 then
        R.Photo.ViewPending := False;
      if R.OK then
        CachePut(R);
    end;
    jkProbe:
    begin
      if PnlRight.Visible then
        QueueProps;
      if FEditMode and (R.Photo = Cur) then
        UpdateHistInfo;
    end;
  end;
  if (R.Kind = jkThumb) and (Tray.Photos.IndexOf(R.Photo) >= 0) then
    Tray.Invalidate;
end;

procedure TMainForm.LibScanDir(Sender: TObject);
begin
  FTreeDirty := True;
  Grid.Relayout;
  TryOpenFile;
end;

function TMainForm.FindPhoto(const Path: string): TPzPhoto;
var
  i, k: Integer;
  F: TPzFolder;
  Dir, Nm: string;
begin
  Result := nil;
  Dir := ExtractFileDir(Path);
  Nm := ExtractFileName(Path);
  for i := 0 to Lib.Folders.Count - 1 do
  begin
    F := TPzFolder(Lib.Folders[i]);
    if F.Path = Dir then
    begin
      for k := 0 to F.Count - 1 do
        if F.Photo(k).Name = Nm then
          Exit(F.Photo(k));
      Exit;
    end;
  end;
end;

{ after the first layout: the Starred section, the scroll and the selection
  as they were at the last close }
procedure TMainForm.RestoreView(Data: PtrInt);
var
  P, Sel: TPzPhoto;
  N: TTreeNode;
begin
  if FEditMode then
    Exit;
  if Settings.ReadBool('view', 'starred', False) and (FStarNode <> nil) then
  begin
    FTreeSync := True;
    Tree.Selected := FStarNode;
    FTreeSync := False;
    ShowStarred;
  end;
  Grid.Relayout;
  Sel := FindPhoto(Settings.ReadString('view', 'selected', ''));
  P := FindPhoto(Settings.ReadString('view', 'topphoto', ''));
  if P <> nil then
    Grid.ScrollToPhoto(P);
  if Sel <> nil then
  begin
    Grid.Select(Sel);
    if P = nil then
      Grid.EnsureVisible(Sel);
  end;
  { the tree on the album at the top }
  if not FStarMode and (Grid.TopFolder <> nil) then
  begin
    N := Tree.Items.FindNodeWithData(Grid.TopFolder);
    if N <> nil then
    begin
      FTreeSync := True;
      Tree.Selected := N;
      N.MakeVisible;
      FTreeSync := False;
    end;
  end;
end;

procedure TMainForm.TryOpenFile;
var
  i, k: Integer;
  F: TPzFolder;
begin
  if FOpenFile = '' then
    Exit;
  for i := 0 to Lib.Folders.Count - 1 do
  begin
    F := TPzFolder(Lib.Folders[i]);
    if F.Path = ExtractFileDir(FOpenFile) then
      for k := 0 to F.Count - 1 do
        if F.Photo(k).Name = ExtractFileName(FOpenFile) then
        begin
          FOpenFile := '';
          Grid.Relayout;
          Grid.Select(F.Photo(k));
          GridOpen(Grid, F.Photo(k));
          Exit;
        end;
  end;
end;

procedure TMainForm.LibScanDone(Sender: TObject);
begin
  if ChkSmart.Down then
    StartClipIndex;
  if ClipIdx <> nil then
    ClipIdx.Kick;
  StartFaceIndex;
  if FaceIdx <> nil then
    FaceIdx.Kick;
  StartCaptionIndex;
  if CapIdx <> nil then
    CapIdx.Kick;
  RebuildTree;
  Grid.Relayout;
  if not FBench and not FGenAll then
    Lib.QueueBackgroundGen;
end;

procedure TMainForm.RebuildTree;
var
  i: Integer;
  F: TPzFolder;
  Year, LastYear: string;
  YNode, N: TTreeNode;
begin
  FTreeDirty := False;
  FTreeSync := True;
  Tree.BeginUpdate;
  try
    Tree.Items.Clear;
    YNode := nil;
    LastYear := #0;
    for i := 0 to Lib.Folders.Count - 1 do
    begin
      F := TPzFolder(Lib.Folders[i]);
      Year := FormatDateTime('yyyy', UnixToDateTimeSafe(F.SortDate));
      if Year <> LastYear then
      begin
        YNode := Tree.Items.Add(nil, Year);
        YNode.ImageIndex := 0;
        YNode.SelectedIndex := 0;
        LastYear := Year;
      end;
      N := Tree.Items.AddChildObject(YNode, F.Name + '  (' + IntToStr(F.Count) + ')', F);
      N.ImageIndex := 1;
      N.SelectedIndex := 1;
    end;
    if Tree.Items.Count > 0 then
      Tree.Items[0].Expand(False);
    { Starred, at the very top }
    if Tree.Items.Count > 0 then
      FStarNode := Tree.Items.Insert(Tree.Items[0], 'Starred')
    else
      FStarNode := Tree.Items.Add(nil, 'Starred');
    FStarNode.ImageIndex := 3;
    FStarNode.SelectedIndex := 3;
  finally
    Tree.EndUpdate;
    FTreeSync := False;
  end;
  FPeopleNode := nil;
  RebuildPeople;
  if FStarMode then
  begin
    FTreeSync := True;
    Tree.Selected := FStarNode;
    FTreeSync := False;
    UpdateStarCount;
  end;
end;

{ Starred: every starred photo of the library, from the top }
procedure TMainForm.ShowStarred;
begin
  FStarMode := True;
  if Grid.PersonOnly then
    ShowPeople(nil);
  ChkStar.Down := True;
  StarChange(nil);
  Grid.SetScrollY(0);
  UpdateStarCount;
end;

{ the stars live in the albums' .picasa.ini, read when the filter is on }
procedure TMainForm.UpdateStarCount;
var
  i, k, n: Integer;
  F: TPzFolder;
begin
  if FStarNode = nil then
    Exit;
  n := 0;
  for i := 0 to Lib.Folders.Count - 1 do
  begin
    F := TPzFolder(Lib.Folders[i]);
    for k := 0 to F.Count - 1 do
      if F.Photo(k).Star then
        Inc(n);
  end;
  FStarNode.Text := Format('Starred  (%d)', [n]);
  LblStatus.Caption := Format('Starred: %d photos', [n]);
end;

{ ---------------- AI models ---------------- }

{ the background indexers whose models are there }
procedure TMainForm.StartBackgroundAI;
begin
  if ChkSmart.Down then
    StartClipIndex;
  StartFaceIndex;
  StartCaptionIndex;
  if ClipIdx <> nil then
    ClipIdx.Kick;
  if FaceIdx <> nil then
    FaceIdx.Kick;
  if CapIdx <> nil then
    CapIdx.Kick;
end;

{ a feature found its model missing (Why): offer to download it; True
  when it is installed now }
function TMainForm.GetModel(const Bundle, Feature, Why: string): Boolean;
begin
  if not PzAIAvailable or FBench then
  begin
    MessageDlg(Feature, Why, mtInformation, [mbOK], 0);
    Exit(False);
  end;
  Result := PzModelsDialog([Bundle], Feature +
    ' needs its model, which is not installed yet.');
  StartBackgroundAI;
end;

procedure TMainForm.ModelsClick(Sender: TObject);
begin
  PzModelsDialog([]);
  StartBackgroundAI;
end;

{ ---------------- scene summaries ---------------- }

procedure TMainForm.StartCaptionIndex;
var
  Why: string;
begin
  if (CapIdx = nil) and not FGenAll and PzCaptionReady(Why) then
    CapIdx := TPzCaptionIndex.Create(FDBPath, FAutoScene or FBench);
end;

{ give the photos their captions, for the search box; a search in
  progress is redone so that new matches show up }
procedure TMainForm.LoadCaptions;
var
  T: TStringArray;
  i, k: Integer;
  F: TPzFolder;
  P: TPzPhoto;
begin
  if CapIdx = nil then
    Exit;
  FCapSeen := CapIdx.Added;
  T := CapIdx.Snapshot;
  for i := 0 to Lib.Folders.Count - 1 do
  begin
    F := TPzFolder(Lib.Folders[i]);
    for k := 0 to F.Count - 1 do
    begin
      P := F.Photo(k);
      if (P.Id >= 0) and (P.Id < Length(T)) and (T[P.Id] <> '-') then
        P.Scene := T[P.Id]
      else
        P.Scene := '';
    end;
  end;
  if Trim(EdSearch.Text) <> '' then
    Grid.Relayout;
end;

{ ---------------- People ---------------- }

procedure TMainForm.StartFaceIndex;
var
  Why: string;
begin
  if (FaceIdx = nil) and not FGenAll and PzFacesReady(Why) then
  begin
    FaceIdx := TPzFaceIndex.Create(FDBPath, FAutoFace or FBench);
    LoadPeopleNames;
    RebuildPeople;
  end;
end;

{ photo id -> photo (a TList indexed by id; nil where none) }
function TMainForm.PhotoMap: TList;
var
  i, k: Integer;
  F: TPzFolder;
  P: TPzPhoto;
begin
  Result := TList.Create;
  for i := 0 to Lib.Folders.Count - 1 do
  begin
    F := TPzFolder(Lib.Folders[i]);
    for k := 0 to F.Count - 1 do
    begin
      P := F.Photo(k);
      if P.Id >= Result.Count then
        Result.Count := P.Id + 1024;
      Result[P.Id] := P;
    end;
  end;
end;

procedure TMainForm.LoadPeopleNames;
var
  Names: TStringList;
  Map: TList;
  i: Integer;
  Id: Int64;
begin
  if FaceIdx = nil then
    Exit;
  Names := FaceIdx.PhotoNames;
  Map := PhotoMap;
  try
    for i := 0 to Names.Count - 1 do
    begin
      Id := StrToInt64Def(Names.Names[i], -1);
      if (Id >= 0) and (Id < Map.Count) and (Map[Id] <> nil) then
        TPzPhoto(Map[Id]).People := Names.ValueFromIndex[i];
    end;
  finally
    Names.Free;
    Map.Free;
  end;
end;

{ the People section at the top of the tree }
procedure TMainForm.RebuildPeople;
var
  i: Integer;
  It: TPzPeopleItem;
  N, Sel: TTreeNode;
  SelKind: TPzPeopleKind;
  SelId: Int64;
  HadSel: Boolean;
begin
  if FaceIdx = nil then
    Exit;
  { the person or group being shown stays selected across the rebuild }
  HadSel := (Tree.Selected <> nil) and (Tree.Selected.Data <> nil) and
    (TObject(Tree.Selected.Data) is TPzPeopleItem);
  SelKind := Low(TPzPeopleKind);
  SelId := 0;
  if HadSel then
  begin
    SelKind := TPzPeopleItem(Tree.Selected.Data).Kind;
    SelId := TPzPeopleItem(Tree.Selected.Data).Id;
  end;
  Sel := nil;
  FTreeSync := True;
  Tree.BeginUpdate;
  try
    if FPeopleNode <> nil then
      FPeopleNode.DeleteChildren
    else
    begin
      { under Starred, above the years }
      if (FStarNode <> nil) and (FStarNode.GetNextSibling <> nil) then
        FPeopleNode := Tree.Items.Insert(FStarNode.GetNextSibling, 'People')
      else if (FStarNode = nil) and (Tree.Items.Count > 0) then
        FPeopleNode := Tree.Items.Insert(Tree.Items[0], 'People')
      else
        FPeopleNode := Tree.Items.Add(nil, 'People');
      FPeopleNode.ImageIndex := 2;
      FPeopleNode.SelectedIndex := 2;
    end;
    if FPeople <> nil then
      for i := 0 to FPeople.Count - 1 do
        TPzPeopleItem(FPeople[i]).Free;
    FreeAndNil(FPeople);
    FPeople := FaceIdx.People(3, 40);
    for i := 0 to FPeople.Count - 1 do
    begin
      It := TPzPeopleItem(FPeople[i]);
      N := Tree.Items.AddChildObject(FPeopleNode, Format('%s  (%d)',
        [It.Name, It.Photos]), It);
      N.ImageIndex := 2;
      N.SelectedIndex := 2;
      if HadSel and (It.Kind = SelKind) and (It.Id = SelId) then
        Sel := N;
    end;
    if FaceIdx.Total > 0 then
      FPeopleNode.Text := Format('People  (%d%% scanned)',
        [FaceIdx.Done * 100 div Max(1, FaceIdx.Total)]);
    FPeopleNode.Expand(False);
    if HadSel then
      if Sel <> nil then
        Tree.Selected := Sel
      else
        Tree.Selected := FPeopleNode; // the group was merged or renamed away
  finally
    Tree.EndUpdate;
    FTreeSync := False;
  end;
end;

procedure TMainForm.ShowPeople(It: TPzPeopleItem);
var
  Ids, Map: TList;
  i, k, n: Integer;
  F: TPzFolder;
  Id: PtrInt;
begin
  for i := 0 to Lib.Folders.Count - 1 do
  begin
    F := TPzFolder(Lib.Folders[i]);
    for k := 0 to F.Count - 1 do
      F.Photo(k).PersonHit := False;
  end;
  Grid.PersonOnly := It <> nil;
  n := 0;
  if (It <> nil) and (FaceIdx <> nil) then
  begin
    Ids := FaceIdx.PhotoIds(It);
    Map := PhotoMap;
    try
      for i := 0 to Ids.Count - 1 do
      begin
        Id := PtrInt(Ids[i]);
        if (Id < Map.Count) and (Map[Id] <> nil) then
        begin
          TPzPhoto(Map[Id]).PersonHit := True;
          Inc(n);
        end;
      end;
    finally
      Ids.Free;
      Map.Free;
    end;
    LblStatus.Caption := Format('%s: %d photos', [It.Name, n]);
  end;
  Grid.Relayout;
  Grid.SetScrollY(0);
end;

{ Picasa's face tags: faces=rect64(...),<hash>;... per photo and
  [Contacts2] <hash>=Name;; in each folder's .picasa.ini }
procedure TMainForm.WritePicasaFaces(const R: TPzFaceRects; const Hash, AName: string);
var
  Map: TList;
  i: Integer;
  P: TPzPhoto;
  Old, FTag: string;
begin
  Map := PhotoMap;
  try
    for i := 0 to High(R) do
    begin
      if (R[i].Photo >= Map.Count) or (Map[R[i].Photo] = nil) then
        Continue;
      P := TPzPhoto(Map[R[i].Photo]);
      P.Folder.EnsureIni;
      FTag := 'rect64(' + PicasaRect64(R[i].X, R[i].Y, R[i].W, R[i].H) + '),' + Hash;
      Old := P.Folder.Ini.ReadValue(P.Name, 'faces');
      if Pos(FTag, Old) = 0 then
      begin
        if Old <> '' then
          Old := Old + ';';
        P.Folder.Ini.WriteValue(P.Name, 'faces', Old + FTag);
      end;
      P.Folder.Ini.WriteValue('Contacts2', Hash, AName + ';;');
      if FDirtyFolders.IndexOf(P.Folder) < 0 then
        FDirtyFolders.Add(P.Folder);
    end;
  finally
    Map.Free;
  end;
  TmrIni.Enabled := False;
  TmrIni.Enabled := True;
end;

{ the face list changed under People: rebuild it, and leave a person's
  photos if they were the ones shown }
procedure TMainForm.PeopleChanged;
begin
  RebuildPeople;
  if Grid.PersonOnly and ((Tree.Selected = nil) or (Tree.Selected.Data = nil) or
    not (TObject(Tree.Selected.Data) is TPzPeopleItem)) then
  begin
    ShowPeople(nil);
    LblStatus.Caption := '';
  end;
end;

{ these only change the face index in the thumbnail database: never a
  photo, never a .picasa.ini }
procedure TMainForm.PeopleRemoveClick(Sender: TObject);
begin
  if (FMenuPeople = nil) or (FaceIdx = nil) then
    Exit;
  if MessageDlg('Remove these faces',
    Format('Hide the faces of "%s" (%d photos) from People? Faces like them found ' +
    'later are hidden too.' + LineEnding + LineEnding +
    'Only the face index changes: your photos and their .picasa.ini stay as they are.',
    [FMenuPeople.Name, FMenuPeople.Photos]), mtConfirmation, [mbYes, mbNo], 0) <> mrYes then
    Exit;
  FaceIdx.RemoveFaces(FMenuPeople);
  FMenuPeople := nil;
  PeopleChanged;
end;

procedure TMainForm.PeopleForgetClick(Sender: TObject);
begin
  if (FMenuPeople = nil) or (FaceIdx = nil) or (FMenuPeople.Kind <> pkPerson) then
    Exit;
  if MessageDlg('Forget this name',
    Format('Forget the name "%s"? Its faces go back to the unnamed groups.' +
    LineEnding + LineEnding +
    'Your photos are not touched. Face tags already written to .picasa.ini ' +
    '(for Picasa) stay there.', [FMenuPeople.Name]), mtConfirmation,
    [mbYes, mbNo], 0) <> mrYes then
    Exit;
  FaceIdx.ForgetName(FMenuPeople.Id);
  FMenuPeople := nil;
  PeopleChanged;
end;

procedure TMainForm.PeopleForgetAllClick(Sender: TObject);
begin
  if FaceIdx = nil then
    Exit;
  if MessageDlg('Forget all faces',
    'Forget every face, group and name Pizzicato has found? The photos are scanned ' +
    'again (when finding faces is on, or when you ask).' + LineEnding +
    LineEnding + 'Only the face index in the thumbnail database is cleared: your photos are not '
    + 'touched, and face tags already written to .picasa.ini (for Picasa) stay there.',
    mtWarning, [mbYes, mbNo], 0) <> mrYes then
    Exit;
  FaceIdx.ForgetAll;
  FMenuPeople := nil;
  PeopleChanged;
end;

procedure TMainForm.PeopleNameClick(Sender: TObject);
var
  S, Hash: string;
  Pid: Int64;
  R: TPzFaceRects;
begin
  if (FMenuPeople = nil) or (FaceIdx = nil) then
    Exit;
  if FMenuPeople.Kind = pkGroup then
    S := ''
  else
    S := FMenuPeople.Name;
  if not InputQuery('People', 'Name:', S) or (Trim(S) = '') then
    Exit;
  S := Trim(S);
  if FMenuPeople.Kind = pkGroup then
  begin
    R := FaceIdx.GroupFaces(FMenuPeople.Id);
    Pid := FaceIdx.NameGroup(FMenuPeople.Id, S, Hash);
    if Pid > 0 then
      WritePicasaFaces(R, Hash, S);
  end
  else
  begin
    { the contact hash stays; [Contacts2] gets the new name }
    if FaceIdx.RenamePerson(FMenuPeople.Id, S) then
      WritePicasaFaces(FaceIdx.PersonFaces(FMenuPeople.Id),
        FaceIdx.PersonHash(FMenuPeople.Id), S);
  end;
  LoadPeopleNames;
  RebuildPeople;
end;

procedure TMainForm.TreeChange(Sender: TObject; Node: TTreeNode);
begin
  if FTreeSync or (Node = nil) then
    Exit;
  if Node = FStarNode then
  begin
    ShowStarred;
    Exit;
  end;
  { leaving Starred: the star filter it turned on goes off }
  if FStarMode then
  begin
    FStarMode := False;
    ChkStar.Down := False;
    StarChange(nil);
    LblStatus.Caption := '';
  end;
  { People: a person or group shows just their photos }
  if (Node = FPeopleNode) or ((Node.Data <> nil) and
    (TObject(Node.Data) is TPzPeopleItem)) then
  begin
    if Node <> FPeopleNode then
      ShowPeople(TPzPeopleItem(Node.Data));
    Exit;
  end;
  if Grid.PersonOnly then
    ShowPeople(nil);
  { the tree following the grid (its album at the top; GTK can report that
    after the fact): nothing to scroll to }
  if (Node.Data <> nil) and (TObject(Node.Data) = Grid.TopFolder) then
    Exit;
  if Node.Data <> nil then
    Grid.ScrollToFolder(TPzFolder(Node.Data))
  else if Node.HasChildren and (Node.GetFirstChild <> nil) and
    (TObject(Node.GetFirstChild.Data) is TPzFolder) then
    Grid.ScrollToFolder(TPzFolder(Node.GetFirstChild.Data));
end;

procedure TMainForm.GridTopFolder(Sender: TObject);
var
  F: TPzFolder;
  N: TTreeNode;
begin
  { a person's photos, or Starred: the tree stays on it }
  if Grid.PersonOnly or FStarMode then
    Exit;
  F := Grid.TopFolder;
  if F = nil then
    Exit;
  N := Tree.Items.FindNodeWithData(F);
  if (N <> nil) and (Tree.Selected <> N) then
  begin
    FTreeSync := True;
    try
      Tree.Selected := N;
      N.MakeVisible;
    finally
      FTreeSync := False;
    end;
  end;
end;

procedure TMainForm.GridOpen(Sender: TObject; P: TPzPhoto);
begin
  SetEditMode(True);
  ShowPhoto(P);
end;

procedure TMainForm.GridSelect(Sender: TObject; P: TPzPhoto);
begin
  SelectionChanged;
end;

procedure TMainForm.StripPick(Sender: TObject; P: TPzPhoto);
begin
  ShowPhoto(P);
end;

procedure TMainForm.SizeChange(Sender: TObject);
begin
  Grid.ThumbSize := TrkSize.Position;
  Strip.ThumbSize := TrkSize.Position;
end;

procedure TMainForm.SearchChange(Sender: TObject);
begin
  Grid.Filter := EdSearch.Text;
  { the CLIP part waits for a pause in the typing }
  TmrSmart.Enabled := False;
  if ChkSmart.Down or Grid.SmartOn then
    TmrSmart.Enabled := True;
end;

procedure TMainForm.SmartClick(Sender: TObject);
var
  Why: string;
begin
  if ChkSmart.Down and not PzClipReady(Why) and not
    GetModel('search', 'Smart search', Why) then
  begin
    ChkSmart.Down := False;
    Exit;
  end;
  if ChkSmart.Down then
    StartClipIndex;
  SmartSearch;
end;

procedure TMainForm.TmrSmartTimer(Sender: TObject);
begin
  TmrSmart.Enabled := False;
  SmartSearch;
end;

procedure TMainForm.StartClipIndex;
var
  Why: string;
begin
  if (ClipIdx = nil) and not FGenAll and PzClipReady(Why) then
    ClipIdx := TPzClipIndex.Create(FDBPath);
end;

{ search by description: CLIP's text embedding of the query against every
  indexed photo; the best matches join the photos the text search finds }
procedure TMainForm.SmartSearch;
var
  Q: array[0..CLIP_DIM - 1] of Single;
  Hits: TPzHits;
  ById: array of TPzPhoto;
  i, k, n: Integer;
  F: TPzFolder;
  P: TPzPhoto;
  Cut: Single;
  T: string;
begin
  for i := 0 to Lib.Folders.Count - 1 do
  begin
    F := TPzFolder(Lib.Folders[i]);
    for k := 0 to F.Count - 1 do
      F.Photo(k).SmartHit := False;
  end;
  T := Trim(EdSearch.Text);
  Grid.SmartOn := False;
  if ChkSmart.Down and (T <> '') and (ClipIdx <> nil) and (ClipIdx.Indexed > 0) then
  begin
    if ClipText = nil then
      ClipText := TPzClipText.Create;
    if ClipText.Embed(T, Q) then
    begin
      Hits := ClipIdx.Search(Q, 1000);
      if Length(Hits) > 0 then
      begin
        { CLIP's cosines are small and close together: keep the photos
          near the best match, and only clear matches }
        Cut := Max(0.235, Hits[0].Score - 0.045);
        SetLength(ById, 0);
        for i := 0 to Lib.Folders.Count - 1 do
        begin
          F := TPzFolder(Lib.Folders[i]);
          for k := 0 to F.Count - 1 do
          begin
            P := F.Photo(k);
            if P.Id >= Length(ById) then
              SetLength(ById, P.Id + 1024);
            ById[P.Id] := P;
          end;
        end;
        n := 0;
        for i := 0 to High(Hits) do
        begin
          if (Hits[i].Score < Cut) or (n >= 400) then
            Break;
          if (Hits[i].Id < Length(ById)) and (ById[Hits[i].Id] <> nil) then
          begin
            ById[Hits[i].Id].SmartHit := True;
            Inc(n);
          end;
        end;
        Grid.SmartOn := True;
        FSmartN := n;
        if FBench then
          BLog(Format('    smart search "%s": %d photos, best %.3f, cut %.3f',
            [T, n, Hits[0].Score, Cut]));
      end;
    end;
  end;
  Grid.Relayout;
end;

procedure TMainForm.StarChange(Sender: TObject);
begin
  Grid.StarOnly := ChkStar.Down;
  { the button turned off by hand: no longer the Starred section }
  if (Sender <> nil) and not ChkStar.Down then
    FStarMode := False;
end;

procedure TMainForm.HiddenChange(Sender: TObject);
begin
  Grid.ShowHidden := ChkHidden.Down;
  if FEditMode then
    Strip.Invalidate;
end;

procedure TMainForm.RawModeChange(Sender: TObject);
var
  i: Integer;
begin
  for i := 0 to Cache.Count - 1 do
    TViewEntry(Cache[i]).Free;
  Cache.Clear;
  FFullReq := nil;
  if FEditMode and (Cur <> nil) then
    ShowPhoto(Cur);
end;

procedure TMainForm.AddFolderClick(Sender: TObject);
var
  Dir: string;
begin
  if SelectDirectory('Add a photo folder to the library',
    GetEnvironmentVariable('HOME'), Dir) then
  begin
    Lib.AddRoot(ExcludeTrailingPathDelimiter(Dir));
    Lib.Roots.Delimiter := ';';
    Lib.Roots.StrictDelimiter := True;
    Settings.WriteString('library', 'roots', Lib.Roots.DelimitedText);
    Lib.StartScan;
  end;
end;

{ ---------------- edit mode ---------------- }

procedure TMainForm.SetEditMode(AOn: Boolean);
begin
  if FEditMode = AOn then
    Exit;
  FEditMode := AOn;
  Viewer.SetMode(vmNormal);
  PnlEdit.Visible := AOn;
  PnlLibrary.Visible := not AOn;
  PnlTop.Visible := not AOn;
  BtnZoom.Visible := AOn;
  UpdateStarButton;
  { the properties/tags panel follows into the editor }
  if AOn then
    PnlRight.Parent := PnlEdit
  else
    PnlRight.Parent := PnlLibrary;
  SyncPanelButtons;
  if AOn then
    Viewer.SetFocus
  else
  begin
    FlushInis;
    if Cur <> nil then
    begin
      Grid.Select(Cur);
      Grid.EnsureVisible(Cur);
    end;
    Grid.SetFocus;
    Grid.Invalidate;
  end;
  SelectionChanged;
end;

function TMainForm.RawFlags: Integer;
begin
  if ChkRawPreview.Checked then
    Result := 0
  else
    Result := PZ_NO_PREVIEW;
end;

{ decode box for the viewer, enlarged for cropped photos }
function TMainForm.ViewBox(P: TPzPhoto; out W, H: Integer): Boolean;
var
  zf: Double;
  t: Integer;
begin
  W := Max(320, Viewer.ClientWidth);
  H := Max(240, Viewer.ClientHeight);
  zf := ChainZoomFactor(ParseChain(P.Filters));
  W := Min(8000, Round(W / zf));
  H := Min(8000, Round(H / zf));
  if Odd(P.Rotate) then
  begin
    t := W;
    W := H;
    H := t;
  end;
  Result := True;
end;

function TMainForm.CacheFind(P: TPzPhoto; MinLevel: Integer): TViewEntry;
var
  i: Integer;
  E: TViewEntry;
begin
  Result := nil;
  for i := 0 to Cache.Count - 1 do
  begin
    E := TViewEntry(Cache[i]);
    if (E.Photo = P) and (E.Level >= MinLevel) and
      ((Result = nil) or (E.Level > Result.Level)) then
      Result := E;
  end;
  if Result <> nil then
  begin
    Inc(CacheClock);
    Result.Stamp := CacheClock;
  end;
end;

procedure TMainForm.CacheTrim;
var
  i, Oldest, nFull: Integer;
begin
  { full-resolution images are 50-100 MB each: keep the current one and one more }
  repeat
    nFull := 0;
    Oldest := -1;
    for i := 0 to Cache.Count - 1 do
      if TViewEntry(Cache[i]).Level = 3 then
      begin
        Inc(nFull);
        if (TViewEntry(Cache[i]).Photo <> Cur) and ((Oldest < 0) or
          (TViewEntry(Cache[i]).Stamp < TViewEntry(Cache[Oldest]).Stamp)) then
          Oldest := i;
      end;
    if (nFull <= 2) or (Oldest < 0) then
      Break;
    TViewEntry(Cache[Oldest]).Free;
    Cache.Delete(Oldest);
  until False;
  while Cache.Count > 10 do
  begin
    Oldest := -1;
    for i := 0 to Cache.Count - 1 do
      if (TViewEntry(Cache[i]).Photo <> Cur) and
        ((Oldest < 0) or (TViewEntry(Cache[i]).Stamp <
        TViewEntry(Cache[Oldest]).Stamp)) then
        Oldest := i;
    if Oldest < 0 then
      Break;
    TViewEntry(Cache[Oldest]).Free;
    Cache.Delete(Oldest);
  end;
end;

procedure TMainForm.CachePut(R: TPzResult);
var
  E: TViewEntry;
  Lvl, i: Integer;
  f: Double;
begin
  if R.Flags and PZ_PREVIEW_ONLY <> 0 then
    Lvl := 1
  else if (R.Flags and PZ_RAW_FULL <> 0) and (R.Token < 0) then
    Lvl := 3
  else
    Lvl := 2;
  if CacheFind(R.Photo, Lvl) <> nil then
    Exit; // already have something at least as good
  { replace lower levels of the same photo -- but keep the screen-size image
    next to a full-resolution one: the fitted view renders from it, fast }
  for i := Cache.Count - 1 downto 0 do
    if (TViewEntry(Cache[i]).Photo = R.Photo) and (TViewEntry(Cache[i]).Level < Lvl) and
      not ((Lvl = 3) and (TViewEntry(Cache[i]).Level = 2)) then
    begin
      TViewEntry(Cache[i]).Free;
      Cache.Delete(i);
    end;
  E := TViewEntry.Create;
  E.Photo := R.Photo;
  E.Img := R.Img;
  PzInit(R.Img); // steal
  E.Level := Lvl;
  Inc(CacheClock);
  E.Stamp := CacheClock;
  Cache.Add(E);
  CacheTrim;
  if (R.Photo = Cur) and (Lvl > FCurLevel) then
  begin
    { the fitted view too when AI deblur waits for the full resolution }
    if (Lvl < 3) or Viewer.Zoom100 or DeblurOf(Cur.Filters, f) or
      (Pos('pzsr', Cur.Filters) > 0) or (Pos('pzface', Cur.Filters) > 0) then
      RenderCurrent;
  end;
end;

procedure TMainForm.RequestViews(P: TPzPhoto; Front: Boolean);
var
  W, H: Integer;
begin
  if (P = nil) or P.ViewPending or (CacheFind(P, 2) <> nil) then
    Exit;
  ViewBox(P, W, H);
  if Front and P.IsRaw then
    Lib.RequestView(P, W, H, PZ_PREVIEW_ONLY, ViewToken, True);
  P.ViewPending := True;
  if Front then
    Lib.RequestView(P, W, H, RawFlags, ViewToken, True)
  else
    Lib.RequestView(P, W, H, RawFlags, 0, False);
end;

procedure TMainForm.ShowPhoto(P: TPzPhoto);
var
  N: TPzPhoto;
begin
  if P = nil then
    Exit;
  if (Cur <> nil) and (Cur <> P) then
    SaveCaption;
  if (Cur <> nil) and (Cur <> P) then
    Viewer.SetMode(vmNormal);
  if Cur <> P then
  begin
    FFullReq := nil;
    if FRemoveMode then
      RemoveCancelClick(nil);
    if AIWorker <> nil then
      AIWorker.CancelOthers(P);
  end;
  Cur := P;
  { edits made in Picasa since the folder was read show up now }
  P.Folder.EnsureIni;
  P.Folder.RefreshIni;
  Inc(ViewToken);
  TmrFull.Enabled := False;
  TmrFull.Enabled := True;
  FCurLevel := 0;
  FOpenT0 := NowSeconds;
  FFirstFullMs := -1;
  Viewer.Zoom100 := False;
  PnlCropOpts.Visible := False;
  if BtnStraighten.Down then
  begin
    BtnStraighten.Down := False;
    StraightenClick(nil);
  end;

  P.Folder.EnsureIni;
  LblName.Caption := Format('%s    %s', [P.Name, P.Folder.Path]);
  UpdateStarButton;
  Strip.SetCurrent(P);
  LoadSlidersFromChain;
  EdCaption.Text := P.Caption;
  Hist.Clear;
  Lib.RequestProbe(P);
  UpdateHistInfo;
  { drop stale prefetches, keep only what's useful now }
  Lib.CancelViews(-1);
  if CacheFind(P, 1) <> nil then
    RenderCurrent
  else
  begin
    Viewer.SetPlaceholder(PzEnsureBmp(P));
    if P.Bmp = nil then
    begin
      P.WantEpoch := Lib.Epoch;
      Lib.RequestThumb(P, Grid.ThumbSize);
    end;
  end;
  RequestViews(P, True);
  { prefetch neighbours: next two and the previous one }
  N := Grid.NextPhoto(P, 1);
  RequestViews(N, False);
  RequestViews(Grid.NextPhoto(P, -1), False);
  if N <> nil then
    RequestViews(Grid.NextPhoto(N, 1), False);
  SelectionChanged;
end;

procedure TMainForm.Navigate(Delta: Integer);
var
  N: TPzPhoto;
begin
  N := Grid.NextPhoto(Cur, Delta);
  if N <> nil then
    ShowPhoto(N);
end;

procedure TMainForm.QueueRender;
begin
  if FRenderQueued then
    Exit;
  FRenderQueued := True;
  Application.QueueAsyncCall(@DoQueuedRender, 0);
end;

procedure TMainForm.DoQueuedRender(Data: PtrInt);
begin
  FRenderQueued := False;
  RenderCurrent;
end;

procedure TMainForm.RenderCurrent;
var
  E: TViewEntry;
  Img, Tmp: Tpz_image;
  T0, s, f: Double;
  W, H: Integer;
  Info: string;
  HistData: Tpz_hist;
  DAmt: Double;
  DKind: TPzAIKind;
  DKey, Pre: string;
  DJob: TPzAIJob;
  RSteps: TStringArray;
  k: Integer;
  Ready: Boolean;
  A: TViewEntry;
  LX, LY: Double;
  Chain: TPzChain;
  SRScale: Integer;
  GeoDone, SRDone, SRShow, FaceOn: Boolean;
  FStr: Double;
  SRK: TPzAIKind;
  GKey, FaceInfo: string;
  SRW, SRH: Integer;
begin
  if Cur = nil then
    Exit;
  if Viewer.Zoom100 then
    E := CacheFind(Cur, 3)
  else
    E := CacheFind(Cur, 2);
  { the fitted view: the screen-size image when there is one }
  if (E <> nil) and (E.Level = 3) and not Viewer.Zoom100 then
    for W := 0 to Cache.Count - 1 do
      if (TViewEntry(Cache[W]).Photo = Cur) and (TViewEntry(Cache[W]).Level = 2) then
        E := TViewEntry(Cache[W]);
  if E = nil then
    E := CacheFind(Cur, 1);
  if E = nil then
    Exit;
  T0 := NowSeconds;
  { AI deblur works at the camera's resolution only (at screen size a shake
    is under a pixel, and the model sharpens resampling noise instead): with
    it, the AI steps run on the full-resolution image (A), and the fitted
    view shows their result scaled down }
  A := E;
  { so does AI upscale (of the camera's pixels), when it is to be shown:
    what is left after the crops is at most PZ_SR_PREVIEW_MP }
  SRShow := UpscaleOf(Cur.Filters, SRScale) and not FRemoveMode and
    (Cur.W * Double(Cur.H) * Sqr(ChainZoomFactor(ParseChain(Cur.Filters))) <=
    PZ_SR_PREVIEW_MP * 1e6 * 1.1);
  { and face restore: faces need every pixel there is }
  FaceOn := FaceRestoreOf(Cur.Filters, FStr) and not FRemoveMode;
  SRK := akUpscale;
  if UpscaleHQOf(Cur.Filters) then
    SRK := akUpscaleHQ;
  if (E.Level = 2) and (DeblurOf(Cur.Filters, DAmt) or SRShow or FaceOn) then
  begin
    A := CacheFind(Cur, 3);
    if A = nil then
    begin
      A := E;
      RequestFull(Cur, True);
    end;
  end;
  { highlight recovery: the photo from the raw decoded with headroom, as the
    image everything else starts from }
  FreeAndNil(FHlrTmp);
  FKeyExtra := '';
  if Cur.IsRaw and (A.Level >= 2) and HLROf(Cur.Filters, DAmt) then
  begin
    FHlrTmp := HlrEntry(A, DAmt);
    if FHlrTmp <> nil then
    begin
      A := FHlrTmp;
      FKeyExtra := '|hlr' + FmtF(DAmt);
    end;
  end;
  if pz_copy(@A.Img, @Img) <> 0 then
    Exit;
  { the chain's AI steps, in order: denoise, deblur, removals. Each one's
    result comes from the cache or is queued on the GPU worker; until it is
    in, the photo shows without it and the later AI steps wait (their input
    is its output). Pre names the steps so far, for the later ones' keys. }
  FAIMsg := '';
  FAIBusy := False;
  Ready := A.Level >= 2;
  Pre := '';
  if Ready and DenoiseOf(Cur.Filters, DAmt, DKind) then
  begin
    DJob := AIGet(DKind, AIKey(Cur, DKind, A.Img.w, A.Img.h), A.Img);
    if DJob <> nil then
      PzMix(Img, DJob.Img, DAmt)
    else
      Ready := False;
    Pre := '|d' + FmtF(DAmt) + IntToStr(Ord(DKind));
  end;
  if Ready and DeblurOf(Cur.Filters, DAmt) and (A.Level < 3) then
  begin
    FAIMsg := FAIMsg + '  ·  AI deblur: decoding the full resolution…';
    FAIBusy := True;
    Ready := False;
  end;
  if Ready and DeblurOf(Cur.Filters, DAmt) then
  begin
    DJob := AIGet(akDeblur, AIKey(Cur, akDeblur, A.Img.w, A.Img.h) + Pre, Img);
    if DJob <> nil then
      PzMix(Img, DJob.Img, DAmt)
    else
      Ready := False;
    Pre := Pre + '|b' + FmtF(DAmt);
  end;
  RSteps := RemoveSteps(Cur.Filters);
  if Ready and (Length(RSteps) > 0) then
  begin
    DKey := AIKey(Cur, akRemove, A.Img.w, A.Img.h) + Pre;
    for k := 0 to High(RSteps) do
    begin
      DKey := DKey + '|r' + RSteps[k];
      DJob := AIGet(akRemove, DKey, Img, PzMaskPath(Cur.Path,
        StrToIntDef(RSteps[k], 0)));
      if DJob = nil then
      begin
        Ready := False;
        Break;
      end;
      pz_free(@Img);
      pz_copy(@DJob.Img, @Img);
    end;
    Pre := Copy(DKey, Length(AIKey(Cur, akRemove, A.Img.w, A.Img.h)) + 1, MaxInt);
  end;
  { AI lens blur: the depth map is the AI part (cached); the blur by depth
    is quick enough to redo at each render }
  if Ready and LensBlurOf(Cur.Filters, LX, LY, DAmt) then
  begin
    DJob := AIGet(akDepth, AIKey(Cur, akDepth, A.Img.w, A.Img.h) + Pre, Img);
    if DJob <> nil then
      pz_lensblur(@Img, @DJob.Img, LX, LY, DAmt);
    Pre := Pre + Format('|l%s,%s,%s', [FmtF(LX), FmtF(LY), FmtF(DAmt)]);
  end;
  { AI upscale: of the full-resolution image cropped and straightened, then
    the other edits on its result (so a slider does not redo it). Shown when
    that is at most PZ_SR_PREVIEW_MP; export always does it }
  Chain := ParseChain(Cur.Filters);
  GeoDone := False;
  SRDone := False;
  { too big to upscale whole for the editor: at 1:1, the part on screen is
    upscaled (a patch over the photo enlarged to the upscaled size) }
  if Ready and UpscaleOf(Cur.Filters, SRScale) and not SRShow and not
    FRemoveMode and Viewer.Zoom100 and (A.Level >= 3) then
  begin
    RenderRegionSR(Img, Chain, SRScale, SRK, A, Pre, T0, E);
    Exit;
  end;
  if UpscaleOf(Cur.Filters, SRScale) and not SRShow and not FRemoveMode then
    FAIMsg := FAIMsg + Format('  ·  AI upscale %dx: at 1:1, of the part on screen',
      [SRScale]);
  FaceInfo := '';
  if Ready and (SRShow or FaceOn) then
  begin
    if A.Level < 3 then
    begin
      FAIMsg := FAIMsg + '  ·  AI: decoding the full resolution…';
      FAIBusy := True;
    end
    else
    begin
      RenderGeometry(Img, Chain);
      GeoDone := True;
      GKey := Pre + '|g' + GeometryKey(Chain);
      if not SRShow then
      { face restore only }
      else if Img.w * Double(Img.h) > PZ_SR_PREVIEW_MP * 1e6 then
        FAIMsg := FAIMsg + Format('  ·  AI upscale %dx: on export only ' +
          '(%.1f MP; crop to %d MP or less to see it here)',
          [SRScale, Img.w * Double(Img.h) / 1e6, PZ_SR_PREVIEW_MP])
      else
      begin
        DJob := AIGet(SRK, AIKey(Cur, SRK, A.Img.w, A.Img.h) + GKey, Img);
        if DJob <> nil then
        begin
          pz_free(@Img);
          if SRScale = 4 then
            pz_copy(@DJob.Img, @Img)
          else
            pz_resize(@DJob.Img, Max(1, DJob.Img.w div 2),
              Max(1, DJob.Img.h div 2), @Img);
          SRDone := True;
          SRW := Img.w;
          SRH := Img.h;
        end;
      end;
      { the faces: of the upscaled image when there is one; until that is
        in, they wait (they are restored once, on the result) }
      if FaceOn and (SRDone or not SRShow or (Img.w * Double(Img.h) >
        PZ_SR_PREVIEW_MP * 1e6)) then
      begin
        if SRDone then
          GKey := GKey + Format('|s%d%s', [SRScale,
            ExtractFileName(PzAIModelFile(SRK))]);
        DJob := AIGet(akFaceRestore, AIKey(Cur, akFaceRestore, A.Img.w, A.Img.h) +
          GKey + Format('|%dx%d', [Img.w, Img.h]), Img);
        if DJob <> nil then
        begin
          PzMix(Img, DJob.Img, FStr);
          if DJob.FromCache then
            FaceInfo := ' · faces restored'
          else
            FaceInfo := Format(' · %d face(s) restored', [DJob.Faces]);
        end;
      end;
    end;
  end;
  if GeoDone and not Viewer.Zoom100 then
  begin
    { the fitted view: down to the view's size before the other edits
      (a quarter turn swaps the sides) }
    W := Max(1, Viewer.ClientWidth - 8);
    H := Max(1, Viewer.ClientHeight - 8);
    if Odd(Cur.Rotate) then
      s := Min(W / Img.h, H / Img.w)
    else
      s := Min(W / Img.w, H / Img.h);
    if s < 1 then
    begin
      pz_resize(@Img, Max(1, Round(Img.w * s)), Max(1, Round(Img.h * s)), @Tmp);
      pz_free(@Img);
      Img := Tmp;
    end;
  end
  { back to screen size for the fitted view }
  else if not GeoDone and (A <> E) and ((Img.w <> E.Img.w) or (Img.h <> E.Img.h)) then
  begin
    pz_resize(@Img, E.Img.w, E.Img.h, @Tmp);
    pz_free(@Img);
    Img := Tmp;
  end;
  { the selection while removing: red over the subject }
  if FRemoveMode and (FRmMask <> nil) and (FRmW > 0) and (FRmH > 0) then
    for k := 0 to Img.w * Img.h - 1 do
      if FRmMask[((k div Img.w) * FRmH div Img.h) * FRmW + (k mod Img.w) *
        FRmW div Img.w] <> 0 then
        Img.px[k] := (Img.px[k] and $FF000000) or
          (((((Img.px[k] shr 16) and 255) + 255) shr 1) shl 16) or
          ((((Img.px[k] shr 8) and 255) shr 1) shl 8) or ((Img.px[k] and 255) shr 1);
  RenderChain(Img, Chain, Cur.Rotate, GeoDone);
  if not Viewer.Zoom100 then
  begin
    W := Max(1, Viewer.ClientWidth - 8);
    H := Max(1, Viewer.ClientHeight - 8);
    s := Min(W / Img.w, H / Img.h);
    if s < 1 then
    begin
      pz_resize(@Img, Max(1, Round(Img.w * s)), Max(1, Round(Img.h * s)), @Tmp);
      pz_free(@Img);
      Img := Tmp;
    end;
  end;
  pz_histogram(@Img, HistData);
  Hist.SetHistogram(HistData);
  if Viewer.Zoom100 then
  begin
    { until the full-resolution decode is in, show the screen-size image
      enlarged to the photo's real size, so 1:1 opens at once, in place }
    f := 1;
    if (E.Level < 3) and not GeoDone and (Max(E.Img.w, E.Img.h) > 0) then
      f := Max(1.0, Max(Cur.W, Cur.H) / Max(E.Img.w, E.Img.h));
    Viewer.SetZoomImage(Img, Round(Img.w * f), Round(Img.h * f)); // takes Img
  end
  else
  begin
    Viewer.SetImage(ImageToBitmap(Img));
    pz_free(@Img);
  end;
  FCurLevel := E.Level;
  FLastRenderMs := (NowSeconds - T0) * 1000;
  if (E.Level >= 2) and (FFirstFullMs < 0) then
    FFirstFullMs := (NowSeconds - FOpenT0) * 1000;
  case E.Level of
    1: Info := 'embedded preview';
    2: if Viewer.Zoom100 then Info := 'screen size, enlarged until full resolution is in'
      else
        Info := 'screen size';
    3: Info := 'full resolution';
  end;
  if Viewer.Zoom100 then
    Info := '1:1 (drag to move, double-click to fit) · ' + Info
  else
    Info := 'fit · ' + Info;
  if GeoDone and (E.Level = 2) then
    Info := StringReplace(Info, 'screen size', 'full resolution', []);
  if SRDone then
    Info := Info + Format(' · AI upscale %dx to %dx%d', [SRScale, SRW, SRH]);
  Info := Info + FaceInfo;
  FBaseInfo := Format('%dx%d  %s  ·  %s  ·  render %.0f ms',
    [Cur.W, Cur.H, Cur.Camera, Info, FLastRenderMs]);
  SetViewerInfo;
end;

procedure TMainForm.SetViewerInfo;
begin
  Viewer.Info := FBaseInfo + FAIMsg;
  if FAIBusy and (FAIFracTag = Pointer(Cur)) then
    Viewer.SetBusy(True, FAIFrac)
  else
    Viewer.SetBusy(FAIBusy);
  Viewer.Invalidate;
end;

{ ---------------- AI ---------------- }

{ what an AI result is of: the file's version, the model and the input size }
function TMainForm.AIKey(P: TPzPhoto; K: TPzAIKind; W, H: Integer): string;
begin
  { v2: tiles that blow up are redone (older cached results may have them) }
  Result := Format('%s|%d|%d|%s|%dx%d|%d|v2', [P.Path, P.MTime, P.Size,
    ExtractFileName(PzAIModelFile(K)), W, H, RawFlags]) + FKeyExtra;
end;

{ an AI result from the cache; else nil, and it is queued on the GPU worker
  (from a copy of Input) unless it is already on the way }
function TMainForm.AIGet(K: TPzAIKind; const Key: string; const Input: Tpz_image;
  const MaskFile: string): TPzAIJob;
var
  J: TPzAIJob;
  Why: string;
begin
  Result := AIFind(Key);
  if Result <> nil then
    Exit;
  if not PzAIReady(K, Why) then
  begin
    FAIMsg := FAIMsg + Format('  ·  %s unavailable', [PZ_AI_NAMES[K]]);
    Exit;
  end;
  if AIWorker = nil then
  begin
    AIWorker := TPzAIWorker.Create;
    AIWorker.OnDone := @AIDone;
    AIWorker.OnProgress := @AIProgress;
  end;
  if not AIWorker.Pending(Key) then
  begin
    J := TPzAIJob.Create;
    J.Kind := K;
    J.Key := Key;
    J.Tag := Cur;
    J.MaskFile := MaskFile;
    J.CachePath := FAIDir + '/' + MD5Print(MD5String(Key)) + '.jpg';
    pz_copy(@Input, @J.Img);
    AIWorker.Submit(J);
  end;
  FAIMsg := FAIMsg + Format('  ·  %s…', [PZ_AI_NAMES[K]]);
  FAIBusy := True;
end;

function TMainForm.AIFind(const Key: string): TPzAIJob;
var
  i: Integer;
begin
  for i := FAICache.Count - 1 downto 0 do
    if TPzAIJob(FAICache[i]).Key = Key then
      Exit(TPzAIJob(FAICache[i]));
  Result := nil;
end;

procedure TMainForm.AIDone(J: TPzAIJob);
var
  i, nBig: Integer;
begin
  if not J.OK then
  begin
    if (J.Tag = Pointer(Cur)) and (J.Error <> '') then
    begin
      FAIMsg := '  ·  ' + PZ_AI_NAMES[J.Kind] + ' failed: ' + J.Error;
      FAIBusy := False;
      SetViewerInfo;
    end;
    J.Free;
    Exit;
  end;
  FAICache.Add(J);
  if J.Tag = FAIFracTag then
    FAIFracTag := nil; // the next step starts from unknown
  { keep a few results; full-resolution ones are large }
  repeat
    nBig := 0;
    for i := 0 to FAICache.Count - 1 do
      if TPzAIJob(FAICache[i]).Img.w * TPzAIJob(FAICache[i]).Img.h > 4000000 then
        Inc(nBig);
    if (FAICache.Count <= 6) and (nBig <= 2) then
      Break;
    for i := 0 to FAICache.Count - 1 do
      if (TPzAIJob(FAICache[i]) <> J) and ((FAICache.Count > 6) or
        (TPzAIJob(FAICache[i]).Img.w * TPzAIJob(FAICache[i]).Img.h > 4000000)) then
      begin
        TPzAIJob(FAICache[i]).Free;
        FAICache.Delete(i);
        Break;
      end;
  until False;
  if FBench then
    BLog(Format('    %s %dx%d: %.0f ms%s', [PZ_AI_NAMES[J.Kind],
      J.Img.w, J.Img.h, J.Seconds * 1000, IfThen(J.FromCache, ' (disk cache)', '')]));
  if J.Tag = Pointer(Cur) then
    QueueRender;
end;

procedure TMainForm.AIProgress(ATag: Pointer; Done, Total: Integer);
begin
  if (ATag <> Pointer(Cur)) or (Total <= 0) then
    Exit;
  FAIMsg := Format('  ·  AI working %d%%', [Done * 100 div Total]);
  FAIBusy := True;
  FAIFrac := Done / Total;
  FAIFracTag := ATag;
  SetViewerInfo;
end;

procedure TMainForm.SetDenoise(AOn: Boolean; Amount: Double; HQ: Boolean);
var
  C: TPzChain;
  i: Integer;
begin
  if Cur = nil then
    Exit;
  Cur.Folder.EnsureIni;
  C := ParseChain(Cur.Filters);
  { the denoise step always comes first: it works on the camera's image }
  if (Length(C) > 0) and (C[0].Name = 'pzdenoise') then
  begin
    for i := 0 to High(C) - 1 do
      C[i] := C[i + 1];
    SetLength(C, Length(C) - 1);
  end;
  if AOn then
  begin
    SetLength(C, Length(C) + 1);
    for i := High(C) downto 1 do
      C[i] := C[i - 1];
    C[0] := MakeFilter('pzdenoise', [FmtF(Amount), IntToStr(Ord(HQ))]);
  end;
  Cur.Filters := ChainToString(C);
  EditsChanged(Cur);
  LoadSlidersFromChain;
end;

procedure TMainForm.DenoiseTileClick(Sender: TObject);
var
  Why: string;
  A: Double;
  K: TPzAIKind;
begin
  if Cur = nil then
    Exit;
  if not PzAIReady(akDenoise, Why) and not GetModel('denoise', 'AI Denoise', Why) then
    Exit;
  if not DenoiseOf(Cur.Filters, A, K) then
    SetDenoise(True, 0.8, False)
  else
    LoadSlidersFromChain;
end;

{ the deblur step goes right after the denoise step (or first): it works on
  the camera's image, denoised, before the other edits }
procedure TMainForm.SetDeblur(AOn: Boolean; Amount: Double);
var
  C: TPzChain;
  i, At: Integer;
begin
  if Cur = nil then
    Exit;
  Cur.Folder.EnsureIni;
  C := ParseChain(Cur.Filters);
  At := 0;
  if (Length(C) > 0) and (C[0].Name = 'pzdenoise') then
    At := 1;
  if (At < Length(C)) and (C[At].Name = 'pzdeblur') then
  begin
    for i := At to High(C) - 1 do
      C[i] := C[i + 1];
    SetLength(C, Length(C) - 1);
  end;
  if AOn then
  begin
    SetLength(C, Length(C) + 1);
    for i := High(C) downto At + 1 do
      C[i] := C[i - 1];
    C[At] := MakeFilter('pzdeblur', [FmtF(Amount)]);
  end;
  Cur.Filters := ChainToString(C);
  EditsChanged(Cur);
  LoadSlidersFromChain;
end;

procedure TMainForm.DeblurTileClick(Sender: TObject);
var
  Why: string;
  A: Double;
begin
  if Cur = nil then
    Exit;
  if not PzAIReady(akDeblur, Why) and not GetModel('deblur', 'AI Deblur', Why) then
    Exit;
  if not DeblurOf(Cur.Filters, A) then
    SetDeblur(True, 1)
  else
    LoadSlidersFromChain;
end;

procedure TMainForm.DeblurOffClick(Sender: TObject);
begin
  SetDeblur(False, 0);
end;

{ the upscale step goes last: RenderCurrent and export run it after the
  crops and straightening, before the other edits }
procedure TMainForm.SetUpscale(AOn: Boolean; Scale: Integer; HQ: Boolean);
var
  C: TPzChain;
  i, k: Integer;
begin
  if Cur = nil then
    Exit;
  Cur.Folder.EnsureIni;
  C := ParseChain(Cur.Filters);
  for i := High(C) downto 0 do
    if C[i].Name = 'pzsr' then
    begin
      for k := i to High(C) - 1 do
        C[k] := C[k + 1];
      SetLength(C, Length(C) - 1);
    end;
  if AOn then
    ChainAppend(C, MakeFilter('pzsr', [IntToStr(Scale), IntToStr(Ord(HQ))]));
  Cur.Filters := ChainToString(C);
  EditsChanged(Cur);
  LoadSlidersFromChain;
end;

procedure TMainForm.UpscaleTileClick(Sender: TObject);
var
  Why: string;
  S: Integer;
begin
  if Cur = nil then
    Exit;
  if not PzAIReady(akUpscale, Why) and not GetModel('upscale', 'AI Upscale', Why) then
    Exit;
  if not UpscaleOf(Cur.Filters, S) then
    SetUpscale(True, 2, False)
  else
    LoadSlidersFromChain;
end;

procedure TMainForm.UpscaleOffClick(Sender: TObject);
begin
  SetUpscale(False, 0, False);
end;

procedure TMainForm.UpscaleDetailClick(Sender: TObject);
var
  S: Integer;
  Why: string;
begin
  if FUpdatingUI or (Cur = nil) or not UpscaleOf(Cur.Filters, S) then
    Exit;
  if RbSRSharp.Checked = UpscaleHQOf(Cur.Filters) then
    Exit;
  if RbSRSharp.Checked and not PzAIReady(akUpscaleHQ, Why) and not
    GetModel('upscale-hq', 'AI Upscale, sharp detail', Why) then
  begin
    LoadSlidersFromChain;
    Exit;
  end;
  SetUpscale(True, S, RbSRSharp.Checked);
end;

procedure TMainForm.SRFacesClick(Sender: TObject);
var
  A: Double;
begin
  if FUpdatingUI or (Cur = nil) then
    Exit;
  if ChkSRFaces.Checked = FaceRestoreOf(Cur.Filters, A) then
    Exit;
  if ChkSRFaces.Checked then
    FaceTileClick(nil)
  else
    SetFaceRestore(False, 0);
  LoadSlidersFromChain;
end;

procedure TMainForm.SetFaceRestore(AOn: Boolean; Strength: Double);
var
  C: TPzChain;
  i, k: Integer;
begin
  if Cur = nil then
    Exit;
  Cur.Folder.EnsureIni;
  C := ParseChain(Cur.Filters);
  for i := High(C) downto 0 do
    if C[i].Name = 'pzface' then
    begin
      for k := i to High(C) - 1 do
        C[k] := C[k + 1];
      SetLength(C, Length(C) - 1);
    end;
  if AOn then
    ChainAppend(C, MakeFilter('pzface', [FmtF(Strength)]));
  Cur.Filters := ChainToString(C);
  EditsChanged(Cur);
  LoadSlidersFromChain;
end;

procedure TMainForm.FaceTileClick(Sender: TObject);
var
  Why: string;
  A: Double;
begin
  if Cur = nil then
    Exit;
  if not PzAIReady(akFaceRestore, Why) and not GetModel('facerestore',
    'AI Face Restore', Why) then
  begin
    LoadSlidersFromChain;
    Exit;
  end;
  if not FaceRestoreOf(Cur.Filters, A) then
    SetFaceRestore(True, 0.8)
  else
    LoadSlidersFromChain;
end;

procedure TMainForm.FaceOffClick(Sender: TObject);
begin
  SetFaceRestore(False, 0);
end;

procedure TMainForm.UpscaleScaleClick(Sender: TObject);
var
  S, Want: Integer;
begin
  if FUpdatingUI then
    Exit;
  Want := IfThen(RbSR4.Checked, 4, 2);
  { the radio buttons also change when the panel is loaded: only a real change }
  if (Cur <> nil) and UpscaleOf(Cur.Filters, S) and (S <> Want) then
    SetUpscale(True, Want, UpscaleHQOf(Cur.Filters));
end;

{ the lens blur step goes after the other AI steps (denoise, deblur,
  removals), before the edits: it works on the uncropped camera image }
procedure TMainForm.SetLensBlur(AOn: Boolean; X, Y, Amount: Double);
var
  C: TPzChain;
  i, At: Integer;
begin
  if Cur = nil then
    Exit;
  Cur.Folder.EnsureIni;
  C := ParseChain(Cur.Filters);
  At := 0;
  while (At < Length(C)) and ((C[At].Name = 'pzdenoise') or
      (C[At].Name = 'pzdeblur') or (C[At].Name = 'pzremove')) do
    Inc(At);
  if (At < Length(C)) and (C[At].Name = 'pzlensblur') then
  begin
    for i := At to High(C) - 1 do
      C[i] := C[i + 1];
    SetLength(C, Length(C) - 1);
  end;
  if AOn then
  begin
    SetLength(C, Length(C) + 1);
    for i := High(C) downto At + 1 do
      C[i] := C[i - 1];
    C[At] := MakeFilter('pzlensblur', [FmtF(X), FmtF(Y), FmtF(Amount)]);
  end;
  Cur.Filters := ChainToString(C);
  EditsChanged(Cur);
  LoadSlidersFromChain;
end;

procedure TMainForm.LensTileClick(Sender: TObject);
var
  Why: string;
  X, Y, A: Double;
begin
  if Cur = nil then
    Exit;
  if not PzAIReady(akDepth, Why) and not GetModel('lensblur', 'AI Lens Blur', Why) then
    Exit;
  if not LensBlurOf(Cur.Filters, X, Y, A) then
    SetLensBlur(True, 0.5, 0.5, 0.5)
  else
    LoadSlidersFromChain;
  LensPickClick(nil);
end;

procedure TMainForm.LensPickClick(Sender: TObject);
begin
  if Cur = nil then
    Exit;
  FLensMode := True;
  Viewer.Zoom100 := False;
  Viewer.SetMode(vmPick);
  LblLens.Caption := 'Click where it should stay sharp';
  QueueRender;
end;

procedure TMainForm.LensOffClick(Sender: TObject);
begin
  FLensMode := False;
  Viewer.SetMode(vmNormal);
  SetLensBlur(False, 0, 0, 0);
end;

{ a click on the shown photo (0..1 of it) -> the upright camera image's frame
  (0..1), undoing the quarter turns and the crops; False under a straighten }
function TMainForm.ViewToCamera(NX, NY: Double; out BX, BY: Double): Boolean;
var
  C: TPzChain;
  i: Integer;
  L, T, R, B: Double;
begin
  case ((Cur.Rotate mod 4) + 4) mod 4 of
    1: begin
      BX := NY;
      BY := 1 - NX;
    end;
    2: begin
      BX := 1 - NX;
      BY := 1 - NY;
    end;
    3: begin
      BX := 1 - NY;
      BY := NX;
    end;
    else
    begin
      BX := NX;
      BY := NY;
    end;
  end;
  C := ParseChain(Cur.Filters);
  for i := High(C) downto 0 do
    if C[i].Name = 'tilt' then
      Exit(False)
    else if (C[i].Name = 'crop64') and (Length(C[i].Args) > 0) and
      Crop64Decode(C[i].Args[0], L, T, R, B) then
    begin
      BX := L + BX * (R - L);
      BY := T + BY * (B - T);
    end;
  Result := True;
end;

procedure TMainForm.RemoveTileClick(Sender: TObject);
var
  Why: string;
begin
  if Cur = nil then
    Exit;
  if not PzAIReady(akRemove, Why) and not GetModel('remove', 'Remove', Why) then
    Exit;
  if ChainHasGeometry(ParseChain(Cur.Filters)) then
  begin
    MessageDlg('Remove', 'Remove works on the uncropped, unstraightened photo: ' +
      'undo the crop or straighten first, then crop again afterwards.',
      mtInformation, [mbOK], 0);
    Exit;
  end;
  FRemoveMode := True;
  FRmPts := nil;
  FRmLab := nil;
  FRmMask := nil;
  Viewer.Zoom100 := False;
  Viewer.SetMode(vmPick);
  LblRemove.Caption :=
    'Click what to remove. Click again to add to it, Shift+click to keep a part.';
  PnlRemove.Visible := True;
end;

{ a click while removing: one more SAM point, in the camera image's frame }
procedure TMainForm.RemovePick(NX, NY: Double);
var
  E: TViewEntry;
  U, V, BX, BY: Double;
  n: Integer;
begin
  { the screen-size image: SAM works at 1024 px anyway }
  E := nil;
  for n := 0 to Cache.Count - 1 do
    if (TViewEntry(Cache[n]).Photo = Cur) and (TViewEntry(Cache[n]).Level = 2) then
      E := TViewEntry(Cache[n]);
  if E = nil then
    E := CacheFind(Cur, 1);
  if E = nil then
    Exit;
  if Length(FRmLab) >= 5 then
  begin
    LblRemove.Caption := 'At most 5 clicks: Remove, or Cancel and start again.';
    Exit;
  end;
  { undo the photo's quarter turns }
  U := NX;
  V := NY;
  case ((Cur.Rotate mod 4) + 4) mod 4 of
    1: begin
      BX := V;
      BY := 1 - U;
    end;
    2: begin
      BX := 1 - U;
      BY := 1 - V;
    end;
    3: begin
      BX := 1 - V;
      BY := U;
    end;
    else
    begin
      BX := U;
      BY := V;
    end;
  end;
  if FSam = nil then
    FSam := TPzSam.Create;
  Screen.Cursor := crHourGlass;
  try
    if not FSam.Embed(AIKey(Cur, akRemove, E.Img.w, E.Img.h), E.Img) then
    begin
      Screen.Cursor := crDefault;
      MessageDlg('Remove', FSam.Error, mtInformation, [mbOK], 0);
      RemoveCancelClick(nil);
      Exit;
    end;
    n := Length(FRmLab);
    SetLength(FRmLab, n + 1);
    SetLength(FRmPts, 2 * (n + 1));
    FRmPts[2 * n] := BX * E.Img.w;
    FRmPts[2 * n + 1] := BY * E.Img.h;
    if GetKeyState(VK_SHIFT) < 0 then
      FRmLab[n] := 0
    else
      FRmLab[n] := 1;
    if FSam.Mask(FRmPts, FRmLab, FRmMask) then
    begin
      FRmW := FSam.W;
      FRmH := FSam.H;
    end;
  finally
    Screen.Cursor := crDefault;
  end;
  LblRemove.Caption := Format('%d click(s). Remove takes the red part out.', [n + 1]);
  RenderCurrent;
end;

procedure TMainForm.RemoveApplyClick(Sender: TObject);
var
  C: TPzChain;
  Dir, F: string;
  k, i, At: Integer;
begin
  if (Cur = nil) or (FRmMask = nil) then
  begin
    RemoveCancelClick(nil);
    Exit;
  end;
  if PzIniReadOnly then
  begin
    MessageDlg('Remove', 'Pizzicato is running read-only (--readonly).',
      mtInformation, [mbOK], 0);
    RemoveCancelClick(nil);
    Exit;
  end;
  { the mask goes next to the photo, in the album's .pizzicato folder }
  Dir := ExtractFilePath(Cur.Path) + '.pizzicato';
  ForceDirectories(Dir);
  k := 1;
  while FileExists(PzMaskPath(Cur.Path, k)) do
    Inc(k);
  F := PzMaskPath(Cur.Path, k);
  if pz_save_png_gray(PAnsiChar(F), FRmW, FRmH, @FRmMask[0]) <> 0 then
  begin
    MessageDlg('Remove', 'Cannot write ' + F, mtError, [mbOK], 0);
    Exit;
  end;
  { after the chain's other AI steps, before everything else }
  Cur.Folder.EnsureIni;
  C := ParseChain(Cur.Filters);
  At := 0;
  while (At < Length(C)) and ((C[At].Name = 'pzdenoise') or
      (C[At].Name = 'pzdeblur') or (C[At].Name = 'pzremove')) do
    Inc(At);
  SetLength(C, Length(C) + 1);
  for i := High(C) downto At + 1 do
    C[i] := C[i - 1];
  C[At] := MakeFilter('pzremove', [IntToStr(k)]);
  Cur.Filters := ChainToString(C);
  Cur.Redo := '';
  RemoveCancelClick(nil);
  EditsChanged(Cur);
end;

procedure TMainForm.RemoveCancelClick(Sender: TObject);
begin
  FRemoveMode := False;
  FRmPts := nil;
  FRmLab := nil;
  FRmMask := nil;
  PnlRemove.Visible := False;
  Viewer.SetMode(vmNormal);
  QueueRender;
end;

procedure TMainForm.DenoiseOffClick(Sender: TObject);
begin
  SetDenoise(False, 0, False);
end;

procedure TMainForm.DenoiseHQClick(Sender: TObject);
var
  A: Double;
  K: TPzAIKind;
  Why: string;
begin
  if FUpdatingUI or (Cur = nil) or not DenoiseOf(Cur.Filters, A, K) then
    Exit;
  if ChkDenoiseHQ.Checked and not PzAIReady(akDenoiseHQ, Why) and not
    GetModel('denoise-hq', 'High quality denoise', Why) then
  begin
    FUpdatingUI := True;
    ChkDenoiseHQ.Checked := False;
    FUpdatingUI := False;
    Exit;
  end;
  SetDenoise(True, A, ChkDenoiseHQ.Checked);
end;

procedure TMainForm.ViewerResize(Sender: TObject);
begin
  if FEditMode and (Cur <> nil) then
    QueueRender;
end;

{ ---------------- edits ---------------- }

procedure TMainForm.LoadSlidersFromChain;
var
  C: TPzChain;
  L: TPzFilter;
  K: TSliderKind;
  Has: Boolean;
  DA, LX, LY: Double;
  DK: TPzAIKind;
  SR, i: Integer;
  T: array[TSliderKind] of Integer;
begin
  FUpdatingUI := True;
  { the new positions first; only the sliders that move are set at the end
    (setting one while it is being dragged makes GTK report it again, and
    the drag would rewrite the same edit forever) }
  for K := Low(TSliderKind) to High(TSliderKind) do
    T[K] := 0;
  try
    if Cur = nil then
      Exit;
    C := ParseChain(Cur.Filters);
    Has := Length(C) > 0;
    if not Has then
      Exit;
    L := C[High(C)];
    { like Picasa, sliders reflect the most recent filter of their kind
      only when it is the last step of the chain }
    if L.Name = 'fill' then T[skFill] := Round(FArg(L, 0) * 100)
    else if L.Name = 'tilt' then T[skTilt] := Round(FArg(L, 0) * 100)
    else if L.Name = 'finetune2' then
    begin
      T[skTFill] := Round(FArg(L, 0) * 100);
      T[skTHigh] := Round(FArg(L, 1) * 100);
      T[skTShadow] := Round(FArg(L, 2) * 100);
      T[skTTemp] := Round(FArg(L, 4) * 100);
    end
    else if L.Name = 'pzbc' then
    begin
      T[skBright] := Round(FArg(L, 0) * 100);
      T[skContrast] := Round(FArg(L, 1) * 100);
    end
    else if L.Name = 'unsharp2' then T[skSharpen] :=
        Round(FArg(L, 0) * 100)
    else if L.Name = 'sat' then T[skSat] := Round(FArg(L, 0) * 100)
    else if L.Name = 'Boost' then T[skBoost] :=
        Round(FArg(L, 0) / 12 * 100)
    else if L.Name = 'pzsoft' then T[skSoft] := Round(FArg(L, 0) * 100)
    else if L.Name = 'pzvignette' then T[skVignette] :=
        Round(FArg(L, 0) * 100)
    else if L.Name = 'pzhdr' then T[skHDR] := Round(FArg(L, 0) * 100)
    else if L.Name = 'pzpres' then
    begin
      T[skVib] := Round(FArg(L, 0) * 100);
      T[skClar] := Round(FArg(L, 1) * 100);
      T[skHaze] := Round(FArg(L, 2) * 100);
    end;
  finally
    { the denoise step is first in the chain, not last }
    if PnlDenoise <> nil then
    begin
      PnlDenoise.Visible := (Cur <> nil) and DenoiseOf(Cur.Filters, DA, DK);
      if PnlDenoise.Visible then
      begin
        T[skDenoise] := Round(DA * 100);
        ChkDenoiseHQ.Checked := DK = akDenoiseHQ;
      end;
    end;
    if PnlDeblur <> nil then
    begin
      PnlDeblur.Visible := (Cur <> nil) and DeblurOf(Cur.Filters, DA);
      if PnlDeblur.Visible then
        T[skDeblur] := Round(DA * 100);
    end;
    if PnlUpscale <> nil then
    begin
      PnlUpscale.Visible := (Cur <> nil) and UpscaleOf(Cur.Filters, SR);
      if PnlUpscale.Visible then
      begin
        LblUpscale.Caption := Format('AI Upscale %dx', [SR]);
        RbSR2.Checked := SR = 2;
        RbSR4.Checked := SR = 4;
        RbSRSharp.Checked := UpscaleHQOf(Cur.Filters);
        RbSRFast.Checked := not RbSRSharp.Checked;
        ChkSRFaces.Checked := FaceRestoreOf(Cur.Filters, DA);
      end;
    end;
    if (CbWB <> nil) and (Cur <> nil) then
      LoadWB(T);
    if (ChkLens <> nil) and (Cur <> nil) then
      LoadLens;
    { the photo's last edit is one of these effects: its slider shows }
    if (Cur <> nil) and (FFxPanel[skHDR] <> nil) then
    begin
      C := ParseChain(Cur.Filters);
      if Length(C) > 0 then
      begin
        for K := skSharpen to skHDR do
          if C[High(C)].Name = FX_FILTER[K] then
            ShowFxPanel(K, False);
        { and a Tuning tool's }
        L := C[High(C)];
        if L.Name = 'pzwb' then
          ShowTunePanel(TP_WB, False)
        else if L.Name = 'finetune2' then
        begin
          if Abs(FArg(L, 4)) > 0.001 then
            ShowTunePanel(TP_COLOR, False)
          else
            ShowTunePanel(TP_LIGHT, False);
        end
        else if L.Name = 'pzhlr' then
          ShowTunePanel(TP_HLR, False)
        else if L.Name = 'pzbc' then
          ShowTunePanel(TP_BC, False)
        else if L.Name = 'pzcurve' then
          ShowTunePanel(TP_CURVE, False)
        else if L.Name = 'pzpres' then
        begin
          if Abs(FArg(L, 2)) > 0.001 then
            ShowTunePanel(TP_HAZE, False)
          else if Abs(FArg(L, 1)) > 0.001 then
            ShowTunePanel(TP_CLAR, False)
          else
            ShowTunePanel(TP_VIB, False);
        end;
      end;
    end;
    if Cur <> nil then
    begin
      Sliders[skHLR].Enabled := Cur.IsRaw;
      if HLROf(Cur.Filters, DA) then
        T[skHLR] := Round(DA * 100);
    end;
    if (Curve <> nil) and (Cur <> nil) then
    begin
      Curve.Reset;
      for i := 0 to High(C) do
        if (C[i].Name = 'pzcurve') and (Length(C[i].Args) > 0) then
          Curve.SetPoints(C[i].Args[0]);
    end;
    if PnlFace <> nil then
    begin
      PnlFace.Visible := (Cur <> nil) and FaceRestoreOf(Cur.Filters, DA);
      if PnlFace.Visible then
        T[skFace] := Round(DA * 100);
    end;
    if PnlLens <> nil then
    begin
      PnlLens.Visible := (Cur <> nil) and LensBlurOf(Cur.Filters, LX, LY, DA);
      if PnlLens.Visible then
      begin
        T[skLens] := Round(DA * 100);
        if not FLensMode then
          LblLens.Caption := Format('Focus at %.0f%%, %.0f%%', [LX * 100, LY * 100]);
      end
      else if FLensMode then
      begin
        FLensMode := False;
        Viewer.SetMode(vmNormal);
      end;
    end;
    for K := Low(TSliderKind) to High(TSliderKind) do
      if Sliders[K].Position <> T[K] then
        Sliders[K].Position := T[K];
    FUpdatingUI := False;
  end;
  UpdateUndoButtons;
end;

procedure TMainForm.EditsChanged(P: TPzPhoto);
begin
  P.Folder.SavePhotoEdits(P);
  if FDirtyFolders.IndexOf(P.Folder) < 0 then
    FDirtyFolders.Add(P.Folder);
  TmrIni.Enabled := False;
  TmrIni.Enabled := True;
  if P = Cur then
  begin
    QueueRender;
    UpdateUndoButtons;
  end;
  Grid.Invalidate;
end;

procedure TMainForm.UpdateUndoButtons;
begin
  if BtnUndo = nil then
    Exit;
  BtnUndo.Enabled := (Cur <> nil) and (Cur.Filters <> '');
  BtnUndoAll.Enabled := BtnUndo.Enabled;
  BtnRedo.Enabled := (Cur <> nil) and (Cur.Redo <> '');
end;

procedure TMainForm.FlushInis;
var
  i: Integer;
begin
  TmrIni.Enabled := False;
  for i := 0 to FDirtyFolders.Count - 1 do
    TPzFolder(FDirtyFolders[i]).FlushIni;
  FDirtyFolders.Clear;
end;

procedure TMainForm.RequestFull(P: TPzPhoto; Front: Boolean);
begin
  if (P = nil) or (CacheFind(P, 3) <> nil) or (FFullReq = P) then
    Exit;
  FFullReq := P;
  Lib.RequestView(P, 0, 0, RawFlags or PZ_RAW_FULL, -1, Front);
end;

{ like Picasa: after half a second on a photo, its full resolution is
  decoded in the background, so 1:1 then opens at once }
procedure TMainForm.TmrFullTimer(Sender: TObject);
begin
  TmrFull.Enabled := False;
  if FEditMode and not FBench and (Cur <> nil) and (CacheFind(Cur, 2) <> nil) then
    RequestFull(Cur, False);
end;

procedure TMainForm.TmrIniTimer(Sender: TObject);
begin
  FlushInis;
end;

procedure TMainForm.SetLastFilter(const AName: string; const AArgs: array of string);
var
  C: TPzChain;
  i: Integer;
begin
  if Cur = nil then
    Exit;
  C := ParseChain(Cur.Filters);
  if (Length(C) > 0) and (C[High(C)].Name = AName) then
  begin
    SetLength(C[High(C)].Args, Length(AArgs));
    for i := 0 to High(AArgs) do
      C[High(C)].Args[i] := AArgs[i];
  end
  else
  begin
    ChainAppend(C, MakeFilter(AName, AArgs));
    Cur.Redo := '';
  end;
  Cur.Filters := ChainToString(C);
  EditsChanged(Cur);
end;

procedure TMainForm.AppendFilter(const AName: string; const AArgs: array of string);
var
  C: TPzChain;
begin
  if Cur = nil then
    Exit;
  C := ParseChain(Cur.Filters);
  ChainAppend(C, MakeFilter(AName, AArgs));
  Cur.Redo := '';
  Cur.Filters := ChainToString(C);
  EditsChanged(Cur);
  LoadSlidersFromChain;
end;

function SV(T: TTrackBar): string;
begin
  Result := FmtF(T.Position / 100);
end;

procedure TMainForm.ApplySlider(K: TSliderKind);
var
  C: TPzChain;
  Neutral: string;
begin
  case K of
    skFill: SetLastFilter('fill', [SV(Sliders[skFill])]);
    skTilt: SetLastFilter('tilt', [SV(Sliders[skTilt]), FmtF(0)]);
    skTFill, skTHigh, skTShadow, skTTemp:
    begin
      Neutral := '00000000';
      C := ParseChain(Cur.Filters);
      if (Length(C) > 0) and (C[High(C)].Name = 'finetune2') and
        (Length(C[High(C)].Args) > 3) then
        Neutral := C[High(C)].Args[3];
      SetLastFilter('finetune2', [SV(Sliders[skTFill]), SV(Sliders[skTHigh]),
        SV(Sliders[skTShadow]), Neutral, SV(Sliders[skTTemp])]);
    end;
    skBright, skContrast: SetLastFilter('pzbc',
        [SV(Sliders[skBright]), SV(Sliders[skContrast])]);
    skSharpen: SetLastFilter('unsharp2', [SV(Sliders[skSharpen])]);
    skSat: SetLastFilter('sat', [SV(Sliders[skSat])]);
    skBoost: SetLastFilter('Boost', [FmtF(Sliders[skBoost].Position / 100 * 12)]);
    skSoft: SetLastFilter('pzsoft', [SV(Sliders[skSoft])]);
    skVignette: SetLastFilter('pzvignette', [SV(Sliders[skVignette])]);
    skHDR: SetLastFilter('pzhdr', [SV(Sliders[skHDR])]);
    skVib, skClar, skHaze: SetLastFilter('pzpres',
        [SV(Sliders[skVib]), SV(Sliders[skClar]), SV(Sliders[skHaze])]);
  end;
end;

procedure TMainForm.SliderChange(Sender: TObject);
var
  K: TSliderKind;
  Other: TSliderKind;
  LX, LY, A: Double;
  DK: TPzAIKind;
begin
  if FUpdatingUI or (Cur = nil) then
    Exit;
  K := TSliderKind(TTrackBar(Sender).Tag);
  { the AI sliders: nothing to do when the step already has this value }
  case K of
    skDenoise: if DenoiseOf(Cur.Filters, A, DK) and
        (Round(A * 100) = Sliders[K].Position) then
        Exit;
    skDeblur: if DeblurOf(Cur.Filters, A) and (Round(A * 100) = Sliders[K].Position) then
        Exit;
    skLens: if LensBlurOf(Cur.Filters, LX, LY, A) and
        (Round(A * 100) = Sliders[K].Position) then
        Exit;
    skFace: if FaceRestoreOf(Cur.Filters, A) and (Round(A * 100) =
        Sliders[K].Position) then
        Exit;
  end;
  if K = skHLR then
  begin
    SetHLR(Sliders[skHLR].Position / 100);
    Exit;
  end;
  if K in [skWBTemp, skWBTint] then
  begin
    SetWB(-1, Sliders[skWBTemp].Position, Sliders[skWBTint].Position);
    Exit;
  end;
  if K = skFace then
  begin
    { a blend too: the faces are restored once }
    SetFaceRestore(True, Sliders[skFace].Position / 100);
    Exit;
  end;
  if K = skDenoise then
  begin
    { the strength is a blend: no new step, and no recomputation }
    SetDenoise(True, Sliders[skDenoise].Position / 100, ChkDenoiseHQ.Checked);
    Exit;
  end;
  if K = skDeblur then
  begin
    SetDeblur(True, Sliders[skDeblur].Position / 100);
    Exit;
  end;
  if K = skLens then
  begin
    if LensBlurOf(Cur.Filters, LX, LY, A) then
      SetLensBlur(True, LX, LY, Sliders[skLens].Position / 100);
    Exit;
  end;
  { switching to a different filter kind: reset the other sliders so the UI
    shows what the new last step contains }
  FUpdatingUI := True;
  for Other := Low(TSliderKind) to High(TSliderKind) do
    if (Other <> K) and not (Other in [skDenoise, skDeblur, skLens,
      skFace, skWBTemp, skWBTint, skHLR]) then
      case K of
        skTFill, skTHigh, skTShadow, skTTemp:
          if not (Other in [skTFill, skTHigh, skTShadow, skTTemp]) then
            Sliders[Other].Position := 0;
        skBright, skContrast:
          if not (Other in [skBright, skContrast]) then Sliders[Other].Position := 0;
        skVib, skClar, skHaze:
          if not (Other in [skVib, skClar, skHaze]) then Sliders[Other].Position := 0;
        else
          Sliders[Other].Position := 0;
      end;
  FUpdatingUI := False;
  ApplySlider(K);
end;

procedure TMainForm.EffectClick(Sender: TObject);
begin
  AppendFilter(FEffNames[TComponent(Sender).Tag], []);
end;

procedure TMainForm.CropClick(Sender: TObject);
begin
  if Cur = nil then
    Exit;
  Viewer.Zoom100 := False;
  Viewer.SetMode(vmCrop);
  AspectChange(nil);
  BtnStraighten.Down := False;
  StraightenClick(nil);
  PnlCropOpts.Top := 157;
  PnlCropOpts.Visible := True;

end;

procedure TMainForm.AspectChange(Sender: TObject);
const
  A: array[0..7] of Double = (0, 4 / 3, 3 / 2, 16 / 9, 1, 5 / 4, 3 / 4, 2 / 3);
begin
  Viewer.CropAspect := A[Max(0, CmbAspect.ItemIndex)];
  if (Viewer.CropAspect > 0) and (Viewer.Bmp <> nil) and
    (Viewer.Bmp.Height > Viewer.Bmp.Width) and (Viewer.CropAspect > 1) then
    Viewer.CropAspect := 1 / Viewer.CropAspect; // portrait photo: rotate the ratio
end;

procedure TMainForm.CropApplyClick(Sender: TObject);
var
  L, T, R, B, x0, y0, x1, y1: Double;
  q: Integer;

  procedure Unrot(xd, yd: Double; out xs, ys: Double);
  begin
    case q of
      1: begin
        xs := yd;
        ys := 1 - xd;
      end;
      2: begin
        xs := 1 - xd;
        ys := 1 - yd;
      end;
      3: begin
        xs := 1 - yd;
        ys := xd;
      end;
      else
      begin
        xs := xd;
        ys := yd;
      end;
    end;
  end;

begin
  if (Cur <> nil) and Viewer.CropRectNorm(L, T, R, B) then
  begin
    { the viewer shows the photo after rotation; crop64 lives before it }
    q := ((Cur.Rotate mod 4) + 4) mod 4;
    Unrot(L, T, x0, y0);
    Unrot(R, B, x1, y1);
    AppendFilter('crop64', [Crop64Encode(Min(x0, x1), Min(y0, y1),
      Max(x0, x1), Max(y0, y1))]);
  end;
  CropCancelClick(nil);
end;

procedure TMainForm.CropCancelClick(Sender: TObject);
begin
  Viewer.SetMode(vmNormal);
  PnlCropOpts.Visible := False;

end;

procedure TMainForm.PickClick(Sender: TObject);
begin
  FWBPick := False;
  Viewer.SetMode(vmPick);
end;

{ ---------------- white balance ---------------- }

const
  { the presets (Lightroom's values); 0 As Shot, 1 Auto, Custom last }
  WB_NAMES: array[0..8] of string = ('As Shot', 'Auto', 'Daylight', 'Cloudy', 'Shade',
    'Tungsten', 'Fluorescent', 'Flash', 'Custom');
  WB_K: array[2..7] of Integer = (5500, 6500, 7500, 2850, 3800, 5500);
  WB_T: array[2..7] of Integer = (10, 10, 10, 0, 21, 0);

{ the light the photo is balanced for as it comes: a raw's camera white
  balance; anything else is taken as balanced already (6500 K, so the
  temperature is relative to the photo's own) }
procedure TMainForm.AsShotWB(P: TPzPhoto; out K0, T0: Single);
var
  k, t: cfloat;
begin
  if P.WBK0 <= 0 then
  begin
    P.WBK0 := 6500;
    P.WBT0 := 0;
    if P.IsRaw and (pz_raw_asshot(PAnsiChar(P.Path), @k, @t) = 0) then
    begin
      P.WBK0 := k;
      P.WBT0 := t;
    end;
  end;
  K0 := P.WBK0;
  T0 := P.WBT0;
end;

{ Mode: 0 as shot (no step), 1 auto, 2..7 a preset, 8 custom; -1 custom
  unless the values are a preset's. The step goes first among the edits
  (after the AI steps that work on the camera's image) }
procedure TMainForm.SetWB(Mode: Integer; K, T: Single);
var
  C: TPzChain;
  i, At, m: Integer;
  K0, T0: Single;
begin
  if Cur = nil then
    Exit;
  AsShotWB(Cur, K0, T0);
  if Mode < 0 then
  begin
    Mode := 8;
    if Cur.IsRaw then
      for m := 2 to 7 do
        if (Round(K) = WB_K[m]) and (Round(T) = WB_T[m]) then
          Mode := m;
  end;
  Cur.Folder.EnsureIni;
  C := ParseChain(Cur.Filters);
  for i := High(C) downto 0 do
    if C[i].Name = 'pzwb' then
    begin
      for m := i to High(C) - 1 do
        C[m] := C[m + 1];
      SetLength(C, Length(C) - 1);
    end;
  if Mode <> 0 then
  begin
    At := 0;
    while (At < Length(C)) and ((C[At].Name = 'pzdenoise') or
        (C[At].Name = 'pzdeblur')) do
      Inc(At);
    SetLength(C, Length(C) + 1);
    for i := High(C) downto At + 1 do
      C[i] := C[i - 1];
    C[At] := MakeFilter('pzwb', [IntToStr(Mode), FmtF(K), FmtF(T), FmtF(K0), FmtF(T0)]);
  end;
  Cur.Filters := ChainToString(C);
  EditsChanged(Cur);
  LoadSlidersFromChain;
end;

{ the combobox and the sliders from the chain (inside LoadSlidersFromChain) }
procedure TMainForm.LoadWB(var T: array of Integer);
var
  C: TPzChain;
  i, Mode, k: Integer;
  K0, T0, KK, TT: Single;
begin
  AsShotWB(Cur, K0, T0);
  { the presets only mean something for a raw }
  if Cur.IsRaw then
    k := 9
  else
    k := 3;
  if CbWB.Items.Count <> k then
  begin
    CbWB.Items.Clear;
    if Cur.IsRaw then
      for i := 0 to 8 do
        CbWB.Items.Add(WB_NAMES[i])
    else
    begin
      CbWB.Items.Add(WB_NAMES[0]);
      CbWB.Items.Add(WB_NAMES[1]);
      CbWB.Items.Add(WB_NAMES[8]);
    end;
  end;
  Mode := 0;
  KK := K0;
  TT := T0;
  C := ParseChain(Cur.Filters);
  for i := 0 to High(C) do
    if C[i].Name = 'pzwb' then
    begin
      Mode := Round(FArg(C[i], 0, 8));
      KK := FArg(C[i], 1, K0);
      TT := FArg(C[i], 2, T0);
    end;
  T[Ord(skWBTemp)] := EnsureRange(Round(KK), 2000, 25000);
  T[Ord(skWBTint)] := EnsureRange(Round(TT), -150, 150);
  if not Cur.IsRaw and (Mode >= 2) then
    Mode := 2 // Custom is the third item here
  else if Mode > 8 then
    Mode := 8;
  CbWB.ItemIndex := Mode;
end;

procedure TMainForm.WBChange(Sender: TObject);
var
  i: Integer;
  K0, T0: Single;
  k, t: cfloat;
  E: TViewEntry;
  Img: Tpz_image;
  C: TPzChain;
begin
  if FUpdatingUI or (Cur = nil) then
    Exit;
  i := CbWB.ItemIndex;
  if not Cur.IsRaw and (i = 2) then
    i := 8;
  AsShotWB(Cur, K0, T0);
  case i of
    0: SetWB(0, K0, T0);
    1:
    begin
      { auto: grey world on the photo as shown without its white balance;
        the result is stored, so the thumbnail and the export agree }
      E := CacheFind(Cur, 2);
      if E = nil then
        E := CacheFind(Cur, 1);
      if E = nil then
        Exit;
      if pz_copy(@E.Img, @Img) <> 0 then
        Exit;
      C := ParseChain(Cur.Filters);
      for i := High(C) downto 0 do
        if C[i].Name = 'pzwb' then
          C[i].Name := 'pzwb-off';
      RenderChain(Img, C, 0);
      pz_wb_auto(@Img, K0, T0, @k, @t);
      pz_free(@Img);
      SetWB(1, k, t);
    end;
    2..7: SetWB(i, WB_K[i], WB_T[i]);
    else
      SetWB(8, Sliders[skWBTemp].Position, Sliders[skWBTint].Position);
  end;
end;

{ ---------------- AI upscale of the part on screen ---------------- }

{ Img: the full-resolution photo after its AI steps. The view at 1:1 of the
  upscaled photo covers about (view / S) of it: that region (on a 128 px
  grid, with a margin, so a short pan finds it computed) goes to the
  upscaler; the rest shows the photo enlarged. Takes Img. }
procedure TMainForm.RenderRegionSR(var Img: Tpz_image; const Chain: TPzChain;
  S: Integer; SRK: TPzAIKind; A: TViewEntry; const Pre: string; T0: Double;
  E: TViewEntry);
const
  G = 128;
var
  LW, LH, CX, CY, RX0, RY0, RX1, RY1, r: Integer;
  Crop, P, T: Tpz_image;
  DJob: TPzAIJob;
  HistData: Tpz_hist;
  Info: string;
begin
  RenderGeometry(Img, Chain);
  if Cur.Rotate <> 0 then
    pz_rotate90(@Img, Cur.Rotate);
  LW := Img.w * S;
  LH := Img.h * S;
  CX := Round(Viewer.ZoomU * LW);
  CY := Round(Viewer.ZoomV * LH);
  RX0 := Max(0, ((CX - Viewer.ClientWidth div 2) div S - G div 2) div G * G);
  RY0 := Max(0, ((CY - Viewer.ClientHeight div 2) div S - G div 2) div G * G);
  RX1 := Min(Img.w, ((CX + Viewer.ClientWidth div 2) div S + G div 2 + G - 1) div G * G);
  RY1 := Min(Img.h, ((CY + Viewer.ClientHeight div 2) div S + G div
    2 + G - 1) div G * G);
  DJob := nil;
  if (RX1 - RX0 >= 8) and (RY1 - RY0 >= 8) then
  begin
    PzInit(Crop);
    if pz_alloc(@Crop, RX1 - RX0, RY1 - RY0) = 0 then
    begin
      for r := 0 to Crop.h - 1 do
        Move(Img.px[PtrUInt(RY0 + r) * PtrUInt(Img.w) + PtrUInt(RX0)],
          Crop.px[PtrUInt(r) * PtrUInt(Crop.w)], Crop.w * 4);
      DJob := AIGet(SRK, AIKey(Cur, SRK, A.Img.w, A.Img.h) + Pre +
        '|g' + GeometryKey(Chain) + Format('|r%d|%d,%d,%d,%d',
        [Cur.Rotate, RX0, RY0, RX1, RY1]), Crop);
      pz_free(@Crop);
    end;
  end;
  { the photo with its other edits, enlarged to the upscaled size }
  RenderChain(Img, Chain, 0, True);
  pz_histogram(@Img, HistData);
  Hist.SetHistogram(HistData);
  Viewer.SetZoomImage(Img, LW, LH); // takes Img
  if DJob <> nil then
  begin
    PzInit(P);
    if S = 4 then
      pz_copy(@DJob.Img, @P)
    else
    begin
      PzInit(T);
      pz_resize(@DJob.Img, Max(1, DJob.Img.w div 2), Max(1, DJob.Img.h div 2), @T);
      P := T;
    end;
    RenderChain(P, Chain, 0, True);
    Viewer.SetZoomPatch(P, Rect(RX0 * S, RY0 * S, RX0 * S + P.w, RY0 * S + P.h));
  end;
  FCurLevel := E.Level;
  FLastRenderMs := (NowSeconds - T0) * 1000;
  Info := '1:1 (drag to move, double-click to fit) · full resolution';
  if DJob <> nil then
    Info := Info + Format(' · AI upscale %dx of the part on screen (%dx%d px)',
      [S, (RX1 - RX0) * S, (RY1 - RY0) * S])
  else
    FAIMsg := FAIMsg + Format('  ·  AI upscale %dx of the part on screen…', [S]);
  FBaseInfo := Format('%dx%d  %s  ·  %s  ·  render %.0f ms',
    [Cur.W, Cur.H, Cur.Camera, Info, FLastRenderMs]);
  SetViewerInfo;
end;

{ a drag at 1:1 ended: an upscaled view needs the new part on screen }
procedure TMainForm.ViewerPanned(Sender: TObject);
var
  S: Integer;
begin
  if (Cur <> nil) and UpscaleOf(Cur.Filters, S) then
    QueueRender;
end;

{ ---------------- highlight recovery ---------------- }

{ A's image made again from the raw with its highlights recovered: the
  decode (0.3 s at half size, ~2 s full) is kept for the photo, the mapping
  is a few ms }
function TMainForm.HlrEntry(A: TViewEntry; Amount: Double): TViewEntry;
var
  Key: string;
  Full: Integer;
  M, T: Tpz_image;
begin
  Result := nil;
  Full := Ord(A.Level >= 3);
  Key := Format('%s|%d|%d', [Cur.Path, Cur.MTime, Full]);
  if Key <> FHlrKey then
  begin
    pz_lin16_free(@FHlrLin);
    FHlrKey := '';
    Status.SimpleText := 'Recovering highlights from the raw …';
    Application.ProcessMessages;
    if pz_raw_linear(PAnsiChar(Cur.Path), 1 - Full, @FHlrLin) <> 0 then
    begin
      Status.SimpleText := 'Highlight recovery: cannot read the raw';
      Exit;
    end;
    FHlrKey := Key;
    Status.SimpleText := '';
  end;
  PzInit(M);
  if pz_hlr_map(@FHlrLin, Amount, @M) <> 0 then
    Exit;
  Result := TViewEntry.Create;
  Result.Photo := Cur;
  Result.Level := A.Level;
  if (M.w = A.Img.w) and (M.h = A.Img.h) then
    Result.Img := M
  else
  begin
    PzInit(T);
    pz_resize(@M, A.Img.w, A.Img.h, @T);
    pz_free(@M);
    Result.Img := T;
  end;
  { the photo as it is shown (the camera's preview, or LibRaw's usual
    render) keeps its look: the recovered render is matched to it, from the
    same raw rendered without the recovery }
  PzInit(M);
  if pz_hlr_map(@FHlrLin, 0, @M) = 0 then
  begin
    pz_match_tones(@M, @A.Img, @Result.Img);
    pz_free(@M);
  end;
end;

{ the step goes first: it is how the raw is read }
procedure TMainForm.SetHLR(Amount: Double);
var
  C: TPzChain;
  i, k: Integer;
begin
  if Cur = nil then
    Exit;
  Cur.Folder.EnsureIni;
  C := ParseChain(Cur.Filters);
  for i := High(C) downto 0 do
    if C[i].Name = 'pzhlr' then
    begin
      for k := i to High(C) - 1 do
        C[k] := C[k + 1];
      SetLength(C, Length(C) - 1);
    end;
  if Amount > 0 then
  begin
    SetLength(C, Length(C) + 1);
    for i := High(C) downto 1 do
      C[i] := C[i - 1];
    C[0] := MakeFilter('pzhlr', [FmtF(Amount)]);
  end;
  Cur.Filters := ChainToString(C);
  EditsChanged(Cur);
end;

{ ---------------- the Effects tab's slider effects ---------------- }

{ open K's slider (Toggle: close it when it is the one open) }
procedure TMainForm.ShowFxPanel(K: TSliderKind; Toggle: Boolean);
var
  J: TSliderKind;
  Open: Boolean;
begin
  if not (K in [skSharpen..skHDR]) then
    Exit;
  Open := not (Toggle and FFxPanel[K].Visible);
  for J := skSharpen to skHDR do
    if J <> K then
      FFxPanel[J].Visible := False;
  FFxPanel[K].Visible := Open;
end;

procedure TMainForm.ShowTunePanel(I: Integer; Toggle: Boolean);
var
  J: Integer;
  Open: Boolean;
begin
  if (I < 0) or (I > High(FTunePanel)) or (FTunePanel[I] = nil) then
    Exit;
  Open := not (Toggle and FTunePanel[I].Visible);
  for J := 0 to High(FTunePanel) do
    if J <> I then
      FTunePanel[J].Visible := False;
  FTunePanel[I].Visible := Open;
end;

procedure TMainForm.TuneTileClick(Sender: TObject);
begin
  ShowTunePanel(TComponent(Sender).Tag, True);
end;

procedure TMainForm.FxTileClick(Sender: TObject);
begin
  ShowFxPanel(TSliderKind(TComponent(Sender).Tag), True);
end;

procedure TMainForm.FxRemoveClick(Sender: TObject);
var
  K: TSliderKind;
  C: TPzChain;
  i, j: Integer;
begin
  K := TSliderKind(TComponent(Sender).Tag);
  if (Cur = nil) or not (K in [skSharpen..skHDR]) then
    Exit;
  C := ParseChain(Cur.Filters);
  j := 0;
  for i := 0 to High(C) do
    if C[i].Name <> FX_FILTER[K] then
    begin
      C[j] := C[i];
      Inc(j);
    end;
  if j = Length(C) then
    Exit;
  SetLength(C, j);
  Cur.Folder.EnsureIni;
  Cur.Filters := ChainToString(C);
  EditsChanged(Cur);
  LoadSlidersFromChain;
end;

{ ---------------- tone curve ---------------- }

{ one curve step, changed in place where it is (else added at the end) }
procedure TMainForm.CurveChange(Sender: TObject);
var
  C: TPzChain;
  i, k, At: Integer;
  S: string;
begin
  if FUpdatingUI or (Cur = nil) then
    Exit;
  Cur.Folder.EnsureIni;
  S := Curve.GetPoints;
  C := ParseChain(Cur.Filters);
  At := -1;
  for i := 0 to High(C) do
    if C[i].Name = 'pzcurve' then
      At := i;
  if S = '' then
  begin
    if At < 0 then
      Exit;
    for k := At to High(C) - 1 do
      C[k] := C[k + 1];
    SetLength(C, Length(C) - 1);
  end
  else if At >= 0 then
  begin
    SetLength(C[At].Args, 1);
    C[At].Args[0] := S;
  end
  else
  begin
    ChainAppend(C, MakeFilter('pzcurve', [S]));
    Cur.Redo := '';
  end;
  Cur.Filters := ChainToString(C);
  EditsChanged(Cur);
end;

procedure TMainForm.CurveResetClick(Sender: TObject);
begin
  Curve.Reset;
  CurveChange(nil);
end;

{ ---------------- lens corrections ---------------- }

procedure TMainForm.LoadLens;
var
  C: TPzChain;
  i: Integer;
begin
  ChkLens.Checked := False;
  LblLensName.Caption := '';
  C := ParseChain(Cur.Filters);
  for i := 0 to High(C) do
    if (C[i].Name = 'pzlens') and (Length(C[i].Args) >= 6) then
    begin
      ChkLens.Checked := True;
      LblLensName.Caption := Format('%s at %.0f mm, f/%.1f',
        [UnHexStr(C[i].Args[5]), FArg(C[i], 1), FArg(C[i], 2)]);
    end;
end;

{ the lens: the EXIF LensModel, else what exiftool makes of the maker's own
  lens code (Pentax keeps only a number); then lensfun's match. The step
  keeps the match, so the thumbnails and the export need no lookup }
procedure TMainForm.LensCorrClick(Sender: TObject);
var
  C: TPzChain;
  i, k: Integer;
  M: Tpz_meta;
  Lens, Found: string;
  Buf: array[0..255] of AnsiChar;
  Has: Boolean;
begin
  if FUpdatingUI or (Cur = nil) then
    Exit;
  C := ParseChain(Cur.Filters);
  Has := False;
  for i := 0 to High(C) do
    Has := Has or (C[i].Name = 'pzlens');
  if Has = ChkLens.Checked then
    Exit;
  Cur.Folder.EnsureIni;
  if not ChkLens.Checked then
  begin
    for i := High(C) downto 0 do
      if C[i].Name = 'pzlens' then
      begin
        for k := i to High(C) - 1 do
          C[k] := C[k + 1];
        SetLength(C, Length(C) - 1);
      end;
  end
  else
  begin
    FillChar(M, SizeOf(M), 0);
    pz_probe(PAnsiChar(Cur.Path), @M);
    Lens := Trim(StrPas(M.lens));
    if Lens = '' then
    begin
      if RunCommand('exiftool', ['-s3', '-fast', '-LensID', Cur.Path],
        Lens, [poNoConsole]) then
        Lens := Trim(Lens)
      else
        Lens := '';
    end;
    Buf[0] := #0;
    if (Lens = '') or (pz_lens_find(M.make, M.model, PAnsiChar(Lens),
      @Buf[0], SizeOf(Buf)) <> 0) then
    begin
      FUpdatingUI := True;
      ChkLens.Checked := False;
      FUpdatingUI := False;
      if Lens = '' then
        LblLensName.Caption := 'The photo does not say which lens took it.'
      else
        LblLensName.Caption := Lens + ': not in the lensfun database.';
      Exit;
    end;
    Found := StrPas(Buf);
    k := 0;
    while (k < Length(C)) and ((C[k].Name = 'pzdenoise') or (C[k].Name = 'pzdeblur')) do
      Inc(k);
    SetLength(C, Length(C) + 1);
    for i := High(C) downto k + 1 do
      C[i] := C[i - 1];
    C[k] := MakeFilter('pzlens',
      [IntToStr(PZ_LENS_DISTORTION or PZ_LENS_TCA or PZ_LENS_VIGNETTING),
      FmtF(M.focal), FmtF(M.fnumber), HexStr(StrPas(M.make)),
      HexStr(StrPas(M.model)), HexStr(Found)]);
  end;
  Cur.Filters := ChainToString(C);
  EditsChanged(Cur);
  LoadSlidersFromChain;
end;

procedure TMainForm.WBPickClick(Sender: TObject);
begin
  if Cur = nil then
    Exit;
  FWBPick := True;
  Viewer.SetMode(vmPick);
end;

procedure TMainForm.ViewerPick(Sender: TObject; NX, NY: Double);
var
  K0, T0: Single;
  kk, tt: cfloat;
  U, V, A: Double;
  E: TViewEntry;
  Img: Tpz_image;
  C: TPzChain;
  x, y, i, j, n: Integer;
  sr, sg, sb: Int64;
  px: LongWord;
  Hex: string;
begin
  if FRemoveMode then
  begin
    RemovePick(NX, NY);
    Exit;
  end;
  if FLensMode then
  begin
    FLensMode := False;
    Viewer.SetMode(vmNormal);
    if LensBlurOf(Cur.Filters, U, V, A) then
    begin
      if ViewToCamera(NX, NY, U, V) then
        SetLensBlur(True, U, V, A)
      else
        MessageDlg('AI Lens Blur', 'The focus cannot be picked on a straightened ' +
          'photo: undo the straighten, pick the focus, then straighten again.',
          mtInformation, [mbOK], 0);
    end;
    Exit;
  end;
  Viewer.SetMode(vmNormal);
  E := CacheFind(Cur, 1);
  if E = nil then
    Exit;
  { sample the photo as it looks before the current tuning step (the white
    balance picker: as it looks without its white balance) }
  C := ParseChain(Cur.Filters);
  if FWBPick then
  begin
    for i := High(C) downto 0 do
      if C[i].Name = 'pzwb' then
        C[i].Name := 'pzwb-off';
  end
  else if (Length(C) > 0) and (C[High(C)].Name = 'finetune2') then
    SetLength(C, Length(C) - 1);
  if pz_copy(@E.Img, @Img) <> 0 then
    Exit;
  RenderChain(Img, C, Cur.Rotate);
  x := EnsureRange(Round(NX * Img.w), 0, Img.w - 1);
  y := EnsureRange(Round(NY * Img.h), 0, Img.h - 1);
  sr := 0;
  sg := 0;
  sb := 0;
  n := 0;
  for j := Max(0, y - 3) to Min(Img.h - 1, y + 3) do
    for i := Max(0, x - 3) to Min(Img.w - 1, x + 3) do
    begin
      px := Img.px[j * Img.w + i];
      Inc(sb, px and $FF);
      Inc(sg, (px shr 8) and $FF);
      Inc(sr, (px shr 16) and $FF);
      Inc(n);
    end;
  pz_free(@Img);
  if n = 0 then
    Exit;
  if FWBPick then
  begin
    FWBPick := False;
    AsShotWB(Cur, K0, T0);
    pz_wb_from_neutral(LongWord((sr div n) shl 16 or (sg div n) shl 8 or (sb div n)),
      K0, T0, @kk, @tt);
    SetWB(-1, Round(kk), Round(tt));
    Exit;
  end;
  Hex := LowerCase(Format('ff%.2x%.2x%.2x', [sr div n, sg div n, sb div n]));
  C := ParseChain(Cur.Filters);
  if (Length(C) > 0) and (C[High(C)].Name = 'finetune2') and
    (Length(C[High(C)].Args) >= 5) then
  begin
    C[High(C)].Args[3] := Hex;
    Cur.Filters := ChainToString(C);
    EditsChanged(Cur);
  end
  else
    AppendFilter('finetune2', [FmtF(0), FmtF(0), FmtF(0), Hex, FmtF(0)]);
end;

procedure TMainForm.UndoClick(Sender: TObject);
var
  C, R: TPzChain;
  F: TPzFilter;
begin
  if Cur = nil then
    Exit;
  C := ParseChain(Cur.Filters);
  if Length(C) = 0 then
    Exit;
  F := ChainPop(C);
  R := ParseChain(Cur.Redo);
  SetLength(R, Length(R) + 1);
  Move(R[0], R[1], (Length(R) - 1) * SizeOf(TPzFilter));
  FillChar(R[0], SizeOf(TPzFilter), 0);
  R[0] := F;
  Cur.Filters := ChainToString(C);
  Cur.Redo := ChainToString(R);
  EditsChanged(Cur);
  LoadSlidersFromChain;
end;

procedure TMainForm.RedoClick(Sender: TObject);
var
  C, R: TPzChain;
  i: Integer;
begin
  if Cur = nil then
    Exit;
  R := ParseChain(Cur.Redo);
  if Length(R) = 0 then
    Exit;
  C := ParseChain(Cur.Filters);
  ChainAppend(C, R[0]);
  for i := 0 to High(R) - 1 do
    R[i] := R[i + 1];
  SetLength(R, Length(R) - 1);
  Cur.Filters := ChainToString(C);
  Cur.Redo := ChainToString(R);
  EditsChanged(Cur);
  LoadSlidersFromChain;
end;

procedure TMainForm.UndoAllClick(Sender: TObject);
begin
  if (Cur = nil) or (Cur.Filters = '') then
    Exit;
  Cur.Redo := Cur.Filters + Cur.Redo;
  Cur.Filters := '';
  EditsChanged(Cur);
  LoadSlidersFromChain;
end;

procedure TMainForm.ToggleStar(P: TPzPhoto);
begin
  if P = nil then
    Exit;
  P.Folder.EnsureIni;
  P.Star := not P.Star;
  EditsChanged(P);
  if P = Cur then
    UpdateStarButton;
  Strip.Invalidate;
  if FStarMode then
  begin
    UpdateStarCount;
    Grid.Relayout;
  end;
end;

procedure TMainForm.RotatePhoto(P: TPzPhoto; Delta: Integer);
begin
  if P = nil then
    Exit;
  P.Folder.EnsureIni;
  P.Rotate := ((P.Rotate + Delta) mod 4 + 4) mod 4;
  EditsChanged(P);
end;

procedure TMainForm.BackClick(Sender: TObject);
begin
  SetEditMode(False);
end;

{ in the editor the bottom bar's Star says whether the photo is starred }
procedure TMainForm.UpdateStarButton;
begin
  if FEditMode and (Cur <> nil) and Cur.Star then
    BtnTStar.Caption := 'Starred'
  else
    BtnTStar.Caption := 'Star';
end;

procedure TMainForm.StarClick(Sender: TObject);
begin
  ToggleStar(Cur);
end;

procedure TMainForm.RotLClick(Sender: TObject);
begin
  RotatePhoto(Cur, -1);
end;

procedure TMainForm.RotRClick(Sender: TObject);
begin
  RotatePhoto(Cur, 1);
end;

procedure TMainForm.ZoomClick(Sender: TObject);
begin
  if Cur = nil then
    Exit;
  if not Viewer.Zoom100 and (Sender <> Viewer) then
    Viewer.SetZoomCenter(0.5, 0.5);
  Viewer.Zoom100 := not Viewer.Zoom100;
  if Viewer.Zoom100 then
    RequestFull(Cur, True);
  RenderCurrent;
end;

{ one photo of an export: decode at full resolution, the AI steps, the
  chain, an optional AI upscale, then a JPEG. Any thread. }
function ExportImage(const Path, Edits: string; Rot, Flags, Scale: Integer;
  const Dest: string; out W, H: Integer): Boolean;
var
  Img, F: Tpz_image;
  M: Tpz_meta;
  S, NF: Integer;
  FS: Double;
  L: Tpz_lin16;
begin
  Result := False;
  W := 0;
  H := 0;
  PzInit(Img);
  { highlight recovery: the raw read with headroom }
  if HLROf(Edits, FS) and (pz_format_of(PAnsiChar(Path)) = PZ_FMT_RAW) and
    (pz_raw_linear(PAnsiChar(Path), 0, @L) = 0) then
  begin
    pz_hlr_map(@L, FS, @Img);
    pz_lin16_free(@L);
  end
  else if pz_load(PAnsiChar(Path), 0, 0, Flags, @Img, @M) < 0 then
    Exit;
  try
    PzAIApplyChain(Img, Edits, Path, nil);
    { the photo's own AI upscale goes after its crops, before its other
      edits; a larger one asked for in the export dialog wins }
    if UpscaleOf(Edits, S) or FaceRestoreOf(Edits, FS) then
    begin
      RenderGeometry(Img, ParseChain(Edits));
      if not UpscaleOf(Edits, S) then
        S := 1;
      if Max(S, Scale) > 1 then
        PzUpscale(Img, Max(S, Scale), nil, 250, UpscaleHQOf(Edits));
      if FaceRestoreOf(Edits, FS) then
      begin
        PzInit(F);
        if (pz_copy(@Img, @F) = 0) and (PzAIFaceRestore(F, NF) = 0) then
          PzMix(Img, F, FS);
        pz_free(@F);
      end;
      RenderChain(Img, ParseChain(Edits), Rot, True);
    end
    else
    begin
      RenderChain(Img, ParseChain(Edits), Rot);
      if Scale > 1 then
        PzUpscale(Img, Scale);
    end;
    W := Img.w;
    H := Img.h;
    Result := pz_save_jpeg(PAnsiChar(Dest), @Img, 92) = 0;
  finally
    pz_free(@Img);
  end;
end;

type
  TExportThread = class(TThread)
    Paths, Edits, Dests: TStringList;
    Rots: array of Integer;
    Flags, Scale: Integer;
    Done: Integer;
    procedure Execute; override;
    destructor Destroy; override;
  end;

procedure TExportThread.Execute;
var
  i, W, H: Integer;
begin
  for i := 0 to Paths.Count - 1 do
  begin
    if Terminated then
      Break;
    ExportImage(Paths[i], Edits[i], Rots[i], Flags, Scale, Dests[i], W, H);
    Done := i + 1;
  end;
  PzAICloseThread;
end;

destructor TExportThread.Destroy;
begin
  Paths.Free;
  Edits.Free;
  Dests.Free;
  inherited Destroy;
end;

{ export size: the photo's own, or an AI upscale (when the model is there) }
{ ---------------- HDR merge of bracketed photos ---------------- }

type
  TMergeThread = class(TThread)
    Paths: TStringList;
    OutDng, OutJpg: string;
    Info: Tpz_merge_info;
    RC: Integer;
    procedure Execute; override;
    procedure Done;
    destructor Destroy; override;
  end;

procedure TMergeThread.Execute;
var
  A: array of PAnsiChar;
  i: Integer;
begin
  SetLength(A, Paths.Count);
  for i := 0 to Paths.Count - 1 do
    A[i] := PAnsiChar(Paths[i]);
  FillChar(Info, SizeOf(Info), 0);
  { '' = not that one: nil, not an empty name }
  RC := pz_hdr_merge(@A[0], Paths.Count, PAnsiChar(Pointer(OutDng)),
    PAnsiChar(Pointer(OutJpg)), 0.6, @Info);
  Synchronize(@Done);
end;

procedure TMergeThread.Done;
begin
  MainFrm.MergeDone(Self);
end;

destructor TMergeThread.Destroy;
begin
  Paths.Free;
  inherited Destroy;
end;

{ a free name next to Base: Base + Suffix, else with -2, -3, ... }
function FreeName(const Base, Ext: string): string;
var
  k: Integer;
begin
  Result := Base + Ext;
  k := 2;
  while FileExists(Result) do
  begin
    Result := Format('%s-%d%s', [Base, k, Ext]);
    Inc(k);
  end;
end;

procedure TMainForm.MergeHDRClick(Sender: TObject);
var
  L: TList;
  F: TForm;
  R: TRadioGroup;
  B1, B2: TButton;
  T: TMergeThread;
  i, Kind: Integer;
  P: TPzPhoto;
  Names: TStringList;
  Base: string;
begin
  L := TList.Create;
  Names := TStringList.Create;
  try
    TrayPhotos(L);
    if (L.Count < 2) or (L.Count > PZ_MERGE_MAX) then
    begin
      MessageDlg('Merge to HDR', Format('Select 2 to %d bracketed photos of the same ' +
        'scene (the same size, taken one after another), then Merge to HDR.',
        [PZ_MERGE_MAX]), mtInformation, [mbOK], 0);
      Exit;
    end;
    for i := 1 to L.Count - 1 do
      if TPzPhoto(L[i]).Folder <> TPzPhoto(L[0]).Folder then
      begin
        MessageDlg('Merge to HDR', 'The photos to merge must be in the same album.',
          mtInformation, [mbOK], 0);
        Exit;
      end;
    F := TForm.CreateNew(nil);
    try
      F.Caption := Format('Merge %d photos to HDR', [L.Count]);
      F.Width := 380;
      F.Height := 200;
      F.Position := poOwnerFormCenter;
      R := TRadioGroup.Create(F);
      R.Parent := F;
      R.SetBounds(10, 8, 360, 130);
      R.Caption := 'Save in the album as';
      R.Items.Add('HDR DNG (a raw with the whole range)');
      R.Items.Add('HDR DNG and a tone-mapped JPEG');
      R.Items.Add('Tone-mapped JPEG only');
      R.ItemIndex := 0;
      B1 := TButton.Create(F);
      B1.Parent := F;
      B1.SetBounds(190, 150, 84, 30);
      B1.Caption := 'Merge';
      B1.ModalResult := mrOk;
      B1.Default := True;
      B2 := TButton.Create(F);
      B2.Parent := F;
      B2.SetBounds(284, 150, 84, 30);
      B2.Caption := 'Cancel';
      B2.ModalResult := mrCancel;
      B2.Cancel := True;
      if F.ShowModal <> mrOk then
        Exit;
      Kind := R.ItemIndex;
    finally
      F.Free;
    end;
    T := TMergeThread.Create(True);
    T.FreeOnTerminate := True;
    T.Paths := TStringList.Create;
    for i := 0 to L.Count - 1 do
    begin
      P := TPzPhoto(L[i]);
      T.Paths.Add(P.Path);
      Names.Add(P.Name);
    end;
    { named after the first of them }
    Names.Sort;
    Base := IncludeTrailingPathDelimiter(TPzPhoto(L[0]).Folder.Path) +
      ChangeFileExt(Names[0], '') + '_HDR';
    if Kind <> 2 then
      T.OutDng := FreeName(Base, '.dng');
    if Kind <> 0 then
      T.OutJpg := FreeName(Base, '.jpg');
    FMergeFolder := TPzPhoto(L[0]).Folder;
    T.Start;
    Status.SimpleText := Format('Merging %d photos to HDR …', [L.Count]);
  finally
    Names.Free;
    L.Free;
  end;
end;

procedure TMainForm.MergeDone(T: TObject);
var
  M: TMergeThread;
  S, Out: string;
  i: Integer;
begin
  M := TMergeThread(T);
  if M.RC <> 0 then
  begin
    Status.SimpleText := 'HDR merge failed';
    MessageDlg('Merge to HDR', 'The merge failed: ' + StrPas(M.Info.error),
      mtError, [mbOK], 0);
    Exit;
  end;
  S := '';
  for i := 0 to M.Paths.Count - 1 do
    { (FPC's Format has no '+' flag) }
    S := S + Format('%s%s %s%.1f EV (moved %d,%d)',
      [IfThen(S = '', '', ', '), ExtractFileName(M.Paths[i]),
      IfThen(M.Info.ev[i] >= 0, '+', ''), M.Info.ev[i], M.Info.dx[i], M.Info.dy[i]]);
  Out := ExtractFileName(M.OutDng);
  if M.OutJpg <> '' then
    Out := Trim(Out + ' ' + ExtractFileName(M.OutJpg));
  Status.SimpleText := Format('HDR merge saved: %s  (%s; %.1f EV over the middle frame)',
    [Out, S, M.Info.range_ev + M.Info.gain_ev]);
  { the new file: the scanner finds it }
  if (FMergeFolder <> nil) and (Lib.Folders.IndexOf(FMergeFolder) >= 0) then
    FMergeFolder.DirMTime := 0;
  Lib.StartScan;
end;

{ ---------------- 3-D model from photos (AnySplat) ---------------- }

type
  TSplatThread = class(TThread)
    Paths: TStringList;
    Filters: array of string;
    Rotates: array of Integer;
    OutMesh, OutPly, OutVol: string;
    Smooth: Integer;
    Complete, TrellisSurface: Boolean;
    RC, Step, Steps: Integer;
    Info, Err, Stage: string;
    procedure Execute; override;
    procedure ShowStep;
    procedure Done;
    destructor Destroy; override;
  end;

function SplatProgress(user: Pointer; done, total: cint): cint; cdecl;
var
  T: TSplatThread;
begin
  T := TSplatThread(user);
  T.Step := done;
  T.Steps := total;
  T.Stage := StrPas(pz_ai_stage);
  TThread.Synchronize(T, @T.ShowStep);
  Result := 0;
end;

procedure TSplatThread.Execute;
var
  Img: array of Tpz_image;
  Meta: Tpz_meta;
  i, n, Sz: Integer;
  Chain: TPzChain;
  Buf: array[0..255] of AnsiChar;
begin
  RC := -1;
  SetLength(Img, Paths.Count);
  n := 0;
  try
    { the photos upright as edited -- lens correction, straightening, crop,
      rotation; not the colour edits -- at up to 1024 px (more before a crop,
      so a crop keeps 1024): the network sees the centre 448 x 448 }
    for i := 0 to Paths.Count - 1 do
    begin
      Chain := ParseChain(Filters[i]);
      Sz := Min(4096, Ceil(1024 / ChainZoomFactor(Chain)));
      PzInit(Img[n]);
      if pz_load(PAnsiChar(Paths[i]), Sz, Sz, 0, @Img[n], @Meta) <> 0 then
      begin
        Err := 'cannot read ' + ExtractFileName(Paths[i]);
        Exit;
      end;
      Inc(n);
      RenderGeometry(Img[n - 1], Chain);
      if Rotates[i] <> 0 then
        pz_rotate90(@Img[n - 1], Rotates[i]);
    end;
    Steps := n + 2;
    Buf[0] := #0;
    RC := pz_ai_splat_make(PAnsiChar(PzAIModelDir + '/' + SPLAT_BACKBONE_FILE),
      PAnsiChar(PzAIModelDir + '/' + SPLAT_HEADS_FILE),
      IfThen(GetEnvironmentVariable('PZ_AI_DEVICE') = 'cpu', PZ_AI_CPU, PZ_AI_OPENCL),
      @Img[0], n, PAnsiChar(Pointer(OutPly)), PAnsiChar(Pointer(OutMesh)),
      PAnsiChar(Pointer(OutVol)), 0, Smooth,
      PAnsiChar(Pointer(IfThen(Complete, PzAIModelDir, ''))),
      IfThen(Complete and TrellisSurface, 1, 0), @SplatProgress, Self,
      @Buf[0], SizeOf(Buf));
    Info := StrPas(PAnsiChar(@Buf[0]));
    if RC <> 0 then
      Err := StrPas(pz_ai_error);
  finally
    for i := 0 to n - 1 do
      pz_free(@Img[i]);
    PzAICloseThread;
    Synchronize(@Done);
  end;
end;

procedure TSplatThread.ShowStep;
begin
  MainFrm.ShowSplatProgress(Step, Steps, Paths.Count, Stage);
end;

procedure TSplatThread.Done;
begin
  MainFrm.Make3DDone(Self);
end;

destructor TSplatThread.Destroy;
begin
  Paths.Free;
  inherited Destroy;
end;

procedure TMainForm.Make3DClick(Sender: TObject);
var
  L: TList;
  F: TForm;
  Lbl: TLabel;
  R, RS: TRadioGroup;
  Cb, CbV, CbT, CbS: TCheckBox;
  B1, B2: TButton;
  SD: TSaveDialog;
  T: TSplatThread;
  i: Integer;
  Names: TStringList;
  Base, Ext: string;
  Ply, Vol, Fill, TrSurf: Boolean;
  Sm: Integer;
begin
  if FSplatBusy then
  begin
    MessageDlg('3-D Model', 'A 3-D model is already being made.',
      mtInformation, [mbOK], 0);
    Exit;
  end;
  if not PzAIAvailable then
  begin
    MessageDlg('3-D Model', 'This Pizzicato was built without AI support (make AI=1).',
      mtInformation, [mbOK], 0);
    Exit;
  end;
  if not PzBundleInstalled('3d') and not PzModelsDialog(['3d'],
    'Making a 3-D model needs the 3-D model (AnySplat, about 2 GB).') then
    Exit;
  L := TList.Create;
  Names := TStringList.Create;
  try
    TrayPhotos(L);
    if (L.Count < 2) or (L.Count > SPLAT_MAX_PHOTOS) then
    begin
      MessageDlg('3-D Model', Format('Select 2 to %d photos of one subject taken from ' +
        'different sides (3 to 8 work best), then Make 3-D Model.',
        [SPLAT_MAX_PHOTOS]), mtInformation, [mbOK], 0);
      Exit;
    end;
    F := TForm.CreateNew(nil);
    try
      F.Caption := Format('3-D model from %d photos', [L.Count]);
      F.Width := 460;
      F.Height := 414;
      F.Position := poOwnerFormCenter;
      Lbl := TLabel.Create(F);
      Lbl.Parent := F;
      Lbl.SetBounds(12, 10, 436, 134);
      Lbl.WordWrap := True;
      Lbl.AutoSize := False;
      Lbl.Caption := 'The photos are used as cropped, straightened and rotated in ' +
        'Pizzicato (colour edits are not applied), then cut to their centre square ' +
        'and seen at 448 x 448 pixels (what the model was trained at): crop each ' +
        'photo to a square around the subject for the most detail. ' +
        'Up to 8 photos run on the GPU, more on the CPU (slower). The first run ' +
        'takes about 20 seconds to set up.';
      R := TRadioGroup.Create(F);
      R.Parent := F;
      R.SetBounds(10, 150, 215, 80);
      R.Caption := 'Mesh (JMesh)';
      R.Items.Add('Binary (.bmsh, smaller)');
      R.Items.Add('Text JSON (.jmsh)');
      R.ItemIndex := 0;
      { floating bits are always dropped; smoothing evens out the bumps
        (Taubin's, without shrinking) }
      RS := TRadioGroup.Create(F);
      RS.Parent := F;
      RS.SetBounds(235, 150, 215, 80);
      RS.Caption := 'Smoothing';
      RS.Columns := 3;
      RS.Items.Add('None');
      RS.Items.Add('Light');
      RS.Items.Add('Strong');
      RS.ItemIndex := 1;
      Cb := TCheckBox.Create(F);
      Cb.Parent := F;
      Cb.SetBounds(14, 240, 436, 24);
      Cb.Caption := 'Also save the 3-D Gaussians (.ply for splat viewers)';
      Cb.Checked := False;
      CbV := TCheckBox.Create(F);
      CbV.Parent := F;
      CbV.SetBounds(14, 266, 436, 24);
      CbV.Caption := 'Also save the distance volume and its weights (.bnii, JNIfTI)';
      CbV.Checked := False;
      { TRELLIS: the object on the table refined, its hidden sides filled }
      CbT := TCheckBox.Create(F);
      CbT.Parent := F;
      CbT.SetBounds(14, 292, 436, 24);
      CbT.Caption := 'Fill in the hidden sides of the object on the table (TRELLIS)';
      CbT.Enabled := PzTrellisReady;
      CbT.Checked := False;
      if not CbT.Enabled then
        CbT.Hint := 'TRELLIS''s models are not in ' + PzAIModelDir
      else
        CbT.Hint := 'A few minutes more on a fast GPU, longer on a slower one';
      CbT.ShowHint := True;
      { TRELLIS's own surface for the object instead of the photos' depth:
        smoother, but its shape rather than what the photos measured }
      CbS := TCheckBox.Create(F);
      CbS.Parent := F;
      CbS.SetBounds(34, 318, 416, 24);
      CbS.Caption := 'Use TRELLIS''s smoother surface for the whole object';
      CbS.Checked := False;
      CbS.Enabled := False;
      CbS.Hint := 'The object''s shape from TRELLIS, coloured from the photos; ' +
        'without it, the photos'' depth makes the seen sides (more detail, more bumps)';
      CbS.ShowHint := True;
      CbT.OnChange := @SplatTrellisToggled;
      CbT.Tag := PtrInt(CbS);
      B1 := TButton.Create(F);
      B1.Parent := F;
      B1.SetBounds(270, 368, 84, 30);
      B1.Caption := 'Save As…';
      B1.ModalResult := mrOk;
      B1.Default := True;
      B2 := TButton.Create(F);
      B2.Parent := F;
      B2.SetBounds(364, 368, 84, 30);
      B2.Caption := 'Cancel';
      B2.ModalResult := mrCancel;
      B2.Cancel := True;
      if F.ShowModal <> mrOk then
        Exit;
      Ext := IfThen(R.ItemIndex = 0, '.bmsh', '.jmsh');
      Ply := Cb.Checked;
      Vol := CbV.Checked;
      Fill := CbT.Enabled and CbT.Checked;
      TrSurf := Fill and CbS.Checked;
      Sm := IfThen(RS.ItemIndex = 0, 0, IfThen(RS.ItemIndex = 1, 10, 30));
    finally
      F.Free;
    end;
    for i := 0 to L.Count - 1 do
      Names.Add(TPzPhoto(L[i]).Name);
    Names.Sort;
    { by default next to the photos, named after the first of them }
    Base := IncludeTrailingPathDelimiter(TPzPhoto(L[0]).Folder.Path) +
      ChangeFileExt(Names[0], '') + '_3D';
    SD := TSaveDialog.Create(nil);
    try
      SD.Title := 'Save the 3-D model as';
      SD.Filter := IfThen(Ext = '.bmsh', 'JMesh binary (*.bmsh)|*.bmsh',
        'JMesh text (*.jmsh)|*.jmsh');
      SD.DefaultExt := Copy(Ext, 2, 4);
      SD.InitialDir := ExtractFileDir(Base);
      SD.FileName := ExtractFileName(FreeName(Base, Ext));
      SD.Options := SD.Options + [ofOverwritePrompt];
      if not SD.Execute then
        Exit;
      Base := SD.FileName;
    finally
      SD.Free;
    end;
    if LowerCase(ExtractFileExt(Base)) <> Ext then
      Base := Base + Ext;
    T := TSplatThread.Create(True);
    T.FreeOnTerminate := True;
    T.Paths := TStringList.Create;
    SetLength(T.Filters, L.Count);
    SetLength(T.Rotates, L.Count);
    for i := 0 to L.Count - 1 do
    begin
      T.Paths.Add(TPzPhoto(L[i]).Path);
      T.Filters[i] := TPzPhoto(L[i]).Filters;
      T.Rotates[i] := TPzPhoto(L[i]).Rotate;
    end;
    T.OutMesh := Base;
    T.Smooth := Sm;
    T.Complete := Fill;
    T.TrellisSurface := TrSurf;
    if Ply then
      T.OutPly := ChangeFileExt(Base, '.ply');
    if Vol then
      T.OutVol := ChangeFileExt(Base, '.bnii');
    FSplatBusy := True;
    { the GPU to the 3-D model: the background work lets it go meanwhile }
    PzGpuHold(True);
    if ClipIdx <> nil then
      ClipIdx.Kick;
    if FaceIdx <> nil then
      FaceIdx.Kick;
    if CapIdx <> nil then
      CapIdx.Kick;
    FSplatStart := NowSeconds;
    ShowSplatProgress(0, 1000, L.Count, 'starting');
    T.Start;
  finally
    Names.Free;
    L.Free;
  end;
end;

{ the 3-D job's progress: a bar at the right of the top bar (drawn here: a themed GTK2
  bar is dark on the dark bar, and the status bar does not draw controls), and on the
  status bar what it is doing }
procedure TMainForm.ShowSplatProgress(Done, Total, NPhotos: Integer;
  const Stage: string);
begin
  if FSplatBar = nil then
  begin
    FSplatBar := TPaintBox.Create(Self);
    FSplatBar.Parent := PnlTop;
    FSplatBar.SetBounds(PnlTop.ClientWidth - 268, 11, 260, 18);
    FSplatBar.Anchors := [akTop, akRight];
    FSplatBar.OnPaint := @SplatBarPaint;
    FSplatBar.ShowHint := True;
  end;
  FSplatPos := EnsureRange(Round(1000.0 * Done / Max(1, Total)), 0, 1000);
  FSplatStage := Stage;
  FSplatPhotos := NPhotos;
  FSplatBar.Hint := Stage;
  FSplatBar.Visible := True;
  FSplatBar.Invalidate;
  ShowSplatStatus;
end;

{ the status line, its clock too (TmrStatus keeps that running through a long step) }
procedure TMainForm.ShowSplatStatus;
var
  E: Integer;
begin
  E := Round(NowSeconds - FSplatStart);
  Status.SimpleText := Format('Making a 3-D model from %d photos: %s  (%d%%, %d:%.2d)',
    [FSplatPhotos, FSplatStage, FSplatPos div 10, E div 60, E mod 60]);
end;

procedure TMainForm.SplatBarPaint(Sender: TObject);
var
  C: TCanvas;
  W, H, X: Integer;
  S: string;
begin
  C := FSplatBar.Canvas;
  W := FSplatBar.Width;
  H := FSplatBar.Height;
  X := W * FSplatPos div 1000;
  C.Brush.Color := clPzCell;
  C.FillRect(0, 0, W, H);
  C.Brush.Color := clPzSel;
  C.FillRect(0, 0, X, H);
  C.Brush.Style := bsClear;
  C.Pen.Color := clPzSub;
  C.Rectangle(0, 0, W, H);
  S := Format('3-D model  %d%%', [FSplatPos div 10]);
  C.Font.Color := clWhite;
  C.Font.Size := 9;
  C.TextOut((W - C.TextWidth(S)) div 2, (H - C.TextHeight(S)) div 2, S);
  C.Brush.Style := bsSolid;
end;

{ the 3-D dialog: TRELLIS's surface only with TRELLIS (the box's Tag holds it) }
procedure TMainForm.SplatTrellisToggled(Sender: TObject);
var
  S: TCheckBox;
begin
  S := TCheckBox(Pointer(TCheckBox(Sender).Tag));
  S.Enabled := TCheckBox(Sender).Checked;
  if not S.Enabled then
    S.Checked := False;
end;

procedure TMainForm.Make3DDone(T: TObject);
var
  S: TSplatThread;
  Out: string;
begin
  S := TSplatThread(T);
  FSplatBusy := False;
  if FSplatBar <> nil then
    FSplatBar.Visible := False;
  PzGpuHold(False);
  if ClipIdx <> nil then
    ClipIdx.Kick;
  if FaceIdx <> nil then
    FaceIdx.Kick;
  if CapIdx <> nil then
    CapIdx.Kick;
  if S.RC <> 0 then
  begin
    Status.SimpleText := '3-D model failed';
    MessageDlg('3-D Model', 'Making the 3-D model failed: ' + S.Err, mtError, [mbOK], 0);
    Exit;
  end;
  Out := ExtractFileName(S.OutMesh);
  if S.OutPly <> '' then
    Out := Out + ' and ' + ExtractFileName(S.OutPly);
  Status.SimpleText := Format('3-D model saved: %s  (%s)', [Out, S.Info]);
  PzShow3D(S.OutMesh);
end;

procedure TMainForm.View3DClick(Sender: TObject);
begin
  PzShow3D('');
end;

procedure TMainForm.Open3DAsync(Data: PtrInt);
begin
  PzShow3D(FOpen3D);
  FOpen3D := '';
end;

function AskExportScale(out Scale: Integer): Boolean;
var
  F: TForm;
  R: TRadioGroup;
  B1, B2: TButton;
begin
  Scale := 1;
  if not PzAIAvailable then
    Exit(True);
  F := TForm.CreateNew(nil);
  try
    F.Caption := 'Export';
    F.Width := 340;
    F.Height := 190;
    F.Position := poOwnerFormCenter;
    R := TRadioGroup.Create(F);
    R.Parent := F;
    R.SetBounds(10, 8, 320, 120);
    R.Caption := 'Size';
    R.Items.Add('Original size (after crop)');
    R.Items.Add('2x larger (AI upscale)');
    R.Items.Add('4x larger (AI upscale)');
    R.ItemIndex := 0;
    B1 := TButton.Create(F);
    B1.Parent := F;
    B1.SetBounds(150, 140, 84, 30);
    B1.Caption := 'Export';
    B1.ModalResult := mrOk;
    B1.Default := True;
    B2 := TButton.Create(F);
    B2.Parent := F;
    B2.SetBounds(244, 140, 84, 30);
    B2.Caption := 'Cancel';
    B2.ModalResult := mrCancel;
    B2.Cancel := True;
    Result := F.ShowModal = mrOk;
    if Result then
      Scale := 1 shl R.ItemIndex;

  finally
    F.Free;
  end;
end;

procedure TMainForm.ExportPhotos(L: TList; const Dir: string);
var
  T: TExportThread;
  i, Scale: Integer;
  P: TPzPhoto;
  Suffix, Why: string;
begin
  if not AskExportScale(Scale) then
    Exit;
  { an upscale needs its model: download it now, or stop }
  if (Scale > 1) and not PzAIReady(akUpscale, Why) and not
    GetModel('upscale', 'AI Upscale', Why) then
    Exit;
  Suffix := '';
  if Scale > 1 then
    Suffix := Format('_%dx', [Scale]);
  T := TExportThread.Create(True);
  T.Scale := Scale;
  T.FreeOnTerminate := True;
  T.Paths := TStringList.Create;
  T.Edits := TStringList.Create;
  T.Dests := TStringList.Create;
  SetLength(T.Rots, L.Count);
  T.Flags := RawFlags or PZ_RAW_FULL;
  for i := 0 to L.Count - 1 do
  begin
    P := TPzPhoto(L[i]);
    P.Folder.EnsureIni;
    T.Paths.Add(P.Path);
    T.Edits.Add(P.Filters);
    T.Rots[i] := P.Rotate;
    T.Dests.Add(IncludeTrailingPathDelimiter(Dir) + ChangeFileExt(P.Name, '') +
      Suffix + '.jpg');
  end;
  T.Start;
  Status.SimpleText := Format('Exporting %d photo(s) to %s …', [L.Count, Dir]);
end;

procedure TMainForm.ExportClick(Sender: TObject);
var
  Dir: string;
  L: TList;
begin
  if not SelectDirectory('Export to folder', GetEnvironmentVariable('HOME'), Dir) then
    Exit;
  L := TList.Create;
  try
    TrayPhotos(L);
    if L.Count > 0 then
      ExportPhotos(L, Dir);
  finally
    L.Free;
  end;
end;

{ ---------------- keyboard, status, close ---------------- }

procedure TMainForm.FormKeyDown(Sender: TObject; var Key: Word; Shift: TShiftState);
var
  P: TPzPhoto;
begin
  if (ActiveControl is TEdit) then
    Exit;
  if FEditMode then
    P := Cur
  else
    P := Grid.Selected;
  { star, rotate and tag act on the whole tray, as Picasa's buttons do }
  if (ssCtrl in Shift) and (Key = VK_8) then
    TStarClick(nil)
  else if (ssCtrl in Shift) and (Key = VK_OEM_6) then // ]
    TRotRClick(nil)
  else if (ssCtrl in Shift) and (Key = VK_OEM_4) then // [
    TRotLClick(nil)
  else if (ssCtrl in Shift) and (Key = VK_T) then
    TTagClick(nil)
  else if (Key = VK_DELETE) and (Shift = []) and
    ((FEditMode and not (ActiveControl is TCustomListBox)) or
    (not FEditMode and (ActiveControl = Grid))) then
    MDeleteClick(nil)
  else if FEditMode then
  begin
    if (ssCtrl in Shift) and (Key = VK_Z) then UndoClick(nil)
    else if (ssCtrl in Shift) and (Key = VK_Y) then RedoClick(nil)
    else if Key in [VK_RIGHT, VK_NEXT, VK_SPACE] then Navigate(1)
    else if Key in [VK_LEFT, VK_PRIOR, VK_BACK] then Navigate(-1)
    else if Key = VK_ESCAPE then
    begin
      if Viewer.Zoom100 then ZoomClick(nil)
      else if Viewer.Mode <> vmNormal then CropCancelClick(nil)
      else
        SetEditMode(False);
    end
    else if (Key = VK_RETURN) and (Viewer.Mode = vmCrop) then CropApplyClick(nil)
    else if Key = VK_1 then ZoomClick(nil)
    else
      Exit;
  end
  else
    Exit;
  Key := 0;
end;

procedure TMainForm.UpdateStatus;
var
  P: TPzPhoto;
  n, i: Integer;
begin
  if FEditMode then P := Cur
  else
    P := Grid.Selected;
  n := 0;
  for i := 0 to Lib.Folders.Count - 1 do
    Inc(n, TPzFolder(Lib.Folders[i]).Count);
  if P <> nil then
    Status.SimpleText := Format(
      '%d folders, %d photos    |    %s   %dx%d   %s   %s   %.1f MB',
      [Lib.Folders.Count, n, P.Name, P.W, P.H, FormatTaken(P.Taken),
      P.Camera, P.Size / 1048576])
  else
    Status.SimpleText := Format('%d folders, %d photos', [Lib.Folders.Count, n]);
end;

procedure TMainForm.TmrStatusTimer(Sender: TObject);
var
  S: string;
  T0, T1: Double;
begin
  T1 := NowSeconds;
  if FSplatBusy and (FSplatBar <> nil) and FSplatBar.Visible then
    ShowSplatStatus;
  S := '';
  if Lib.ScanBusy then
    S := 'Scanning folders… ';
  if (Lib.GenTotal > 0) and (Lib.GenDone < Lib.GenTotal) then
    S := S + Format('Building thumbnails %d / %d', [Lib.GenDone, Lib.GenTotal]);
  if (FaceIdx <> nil) and FaceIdx.Auto and (FaceIdx.Total > 0) and
    (FaceIdx.Done < FaceIdx.Total) then
    S := S + Format('  Finding faces %d / %d', [FaceIdx.Done, FaceIdx.Total])
  else if (FaceIdx <> nil) and (FaceIdx.JobDone < FaceIdx.JobTotal) then
    S := S + Format('  Finding faces %d / %d', [FaceIdx.JobDone, FaceIdx.JobTotal]);
  { new groups show up under People now and then }
  Inc(FPeopleTick);
  if (FaceIdx <> nil) and FaceIdx.Changed and (FPeopleTick mod 30 = 0) and not
    FEditMode then
  begin
    FaceIdx.Changed := False;
    T0 := NowSeconds;
    RebuildPeople;
    SlowLog('RebuildPeople', T0);
  end;
  if (ClipIdx <> nil) and (ClipIdx.Total > 0) and (ClipIdx.Indexed < ClipIdx.Total) then
    S := S + Format('  Indexing for smart search %d / %d',
      [ClipIdx.Indexed, ClipIdx.Total]);
  if (CapIdx <> nil) and CapIdx.Auto and (CapIdx.Total > 0) and
    (CapIdx.Done < CapIdx.Total) then
    S := S + Format('  Describing photos %d / %d', [CapIdx.Done, CapIdx.Total])
  else if (CapIdx <> nil) and (CapIdx.JobDone < CapIdx.JobTotal) then
    S := S + Format('  Describing photos %d / %d', [CapIdx.JobDone, CapIdx.JobTotal]);
  { new captions join the search now and then }
  if (CapIdx <> nil) and (CapIdx.Added <> FCapSeen) and
    ((FCapSeen = 0) or (FPeopleTick mod 30 = 0)) and not FEditMode then
  begin
    T0 := NowSeconds;
    LoadCaptions;
    SlowLog('LoadCaptions', T0);
  end;
  if Grid.SmartOn then
    S := S + Format('  Smart search: %d photos', [FSmartN]);
  LblStatus.Caption := S;
  if FTreeDirty and not Lib.ScanBusy then
  begin
    T0 := NowSeconds;
    RebuildTree;
    SlowLog('RebuildTree', T0);
  end;
  SlowLog('status timer', T1);
end;

procedure TMainForm.FormClose(Sender: TObject; var CloseAction: TCloseAction);
var
  i: Integer;
begin
  TmrStatus.Enabled := False;
  TmrIni.Enabled := False;
  FlushInis;
  { sizes are read as 96-dpi sizes that the form scales to the screen:
    save them unscaled, or they grow at each start on a high-dpi screen }
  Settings.WriteInteger('window', 'width', ScaleFormTo96(Width));
  Settings.WriteInteger('window', 'height', ScaleFormTo96(Height));
  Settings.DeleteKey('window', 'tree');
  { where the library was: the photo at the top, the one selected (or being
    edited), and the Starred section }
  if Grid.TopPhoto <> nil then
    Settings.WriteString('view', 'topphoto', Grid.TopPhoto.Path)
  else
    Settings.DeleteKey('view', 'topphoto');
  if FEditMode and (Cur <> nil) then
    Settings.WriteString('view', 'selected', Cur.Path)
  else if Grid.Selected <> nil then
    Settings.WriteString('view', 'selected', Grid.Selected.Path)
  else
    Settings.DeleteKey('view', 'selected');
  Settings.WriteBool('view', 'starred', FStarMode);
  Settings.WriteInteger('view', 'thumbsize', TrkSize.Position);
  Settings.WriteBool('view', 'rawpreview', ChkRawPreview.Checked);
  Settings.WriteBool('view', 'showhidden', ChkHidden.Down);
  Settings.WriteBool('view', 'smartsearch', ChkSmart.Down);
  FreeAndNil(ClipIdx);
  FreeAndNil(ClipText);
  FreeAndNil(FaceIdx);
  FreeAndNil(CapIdx);
  FreeAndNil(FSam);
  if not PnlRight.Visible then
    Settings.WriteInteger('view', 'rightpanel', 0)
  else if RightPages.ActivePage = TabTags then
    Settings.WriteInteger('view', 'rightpanel', 2)
  else
    Settings.WriteInteger('view', 'rightpanel', 1);
  if AIWorker <> nil then
  begin
    AIWorker.Stop;
    FreeAndNil(AIWorker);
  end;
  for i := 0 to FAICache.Count - 1 do
    TPzAIJob(FAICache[i]).Free;
  FAICache.Clear;
  Lib.Shutdown;
  Lib.Free;
  Lib := nil;
end;

{ ---------------- photo tray, properties and tags ---------------- }

procedure TMainForm.BuildBottomBar;
var
  X: Integer;

  function TB(const ACap, AIcon, AHint: string; AW: Integer; H: TNotifyEvent): TBitBtn;
  begin
    Result := AddButton(PnlBottom, ACap, X, 30, AW, H, AIcon);
    Result.Height := 32;
    Result.Hint := AHint;
    Inc(X, AW + 6);
  end;

  function Toggle(AParent: TWinControl; const AIcon, AHint: string;
    AX, AGroup: Integer): TSpeedButton;
  begin
    Result := TSpeedButton.Create(Self);
    Result.Parent := AParent;
    Result.SetBounds(AX, 30, 40, 32);
    Result.Hint := AHint;
    Result.ShowHint := True;
    if AGroup > 0 then
    begin
      Result.GroupIndex := AGroup;
      Result.AllowAllUp := True;
    end;
    PzSetGlyph(Result, AIcon);
  end;

begin
  PnlBottom := TPanel.Create(Self);
  PnlBottom.Parent := Self; // shown under the library and the editor alike
  PnlBottom.Align := alBottom;
  PnlBottom.Height := 112;
  PnlBottom.BevelOuter := bvNone;
  PnlBottom.Color := TColor($2C2C2C);
  PnlBottom.ShowHint := True;

  { Picasa's blue strip: what the tray holds }
  PnlSummary := TPanel.Create(Self);
  PnlSummary.Parent := PnlBottom;
  PnlSummary.Align := alTop;
  PnlSummary.Height := 22;
  PnlSummary.BevelOuter := bvNone;
  PnlSummary.Color := TColor($B0782E);
  LblSummary := TLabel.Create(Self);
  LblSummary.Parent := PnlSummary;
  LblSummary.Align := alClient;
  LblSummary.Alignment := taCenter;
  LblSummary.Layout := tlCenter;
  LblSummary.Font.Color := clWhite;
  LblSummary.Font.Style := [fsBold];

  PnlBotRight := TPanel.Create(Self);
  PnlBotRight.Parent := PnlBottom;
  PnlBotRight.Align := alRight;
  PnlBotRight.Width := 330;
  PnlBotRight.BevelOuter := bvNone;
  PnlBotRight.ParentColor := True;
  { the thumbnail size slider lives here, as in Picasa }
  ImgSize.Parent := PnlBotRight;
  ImgSize.SetBounds(6, 14, PzIconSize, PzIconSize);
  TrkSize.Parent := PnlBotRight;
  TrkSize.SetBounds(32, 8, 180, 32);
  BtnShowProps := Toggle(PnlBotRight, 'info', 'Properties of the selection', 228, 2);
  BtnShowProps.OnClick := @ShowPanelClick;
  BtnShowTags := Toggle(PnlBotRight, 'tag', 'Tags of the selection (Ctrl+T)', 274, 2);
  BtnShowTags.OnClick := @ShowPanelClick;
  BtnShowProps.Top := 8;
  BtnShowTags.Top := 8;

  Tray := TPzTray.Create(Self);
  Tray.Parent := PnlBottom;
  Tray.SetBounds(6, 26, 340, 82);
  Tray.Lib := Lib;
  Tray.OnPick := @TrayPick;

  BtnPin := Toggle(PnlBottom, 'pin',
    'Hold: keep the selected photos in the tray', 352, 0);
  BtnPin.SetBounds(352, 28, 34, 38);
  BtnPin.OnClick := @PinClick;
  BtnClearSel := Toggle(PnlBottom, 'clearsel',
    'Clear the tray and the selection', 352, 0);
  BtnClearSel.SetBounds(352, 70, 34, 38);
  BtnClearSel.OnClick := @ClearSelClick;

  X := 398;
  BtnTStar := TB('Star', 'star', 'Star or unstar the photos in the tray (Ctrl+8)',
    84, @TStarClick);
  BtnTRotL := TB('', 'rotleft', 'Rotate counter-clockwise (Ctrl+[)', 36, @TRotLClick);
  BtnTRotR := TB('', 'rotright', 'Rotate clockwise (Ctrl+])', 36, @TRotRClick);
  BtnTTag := TB('Tag', 'tag', 'Add a tag to the photos in the tray (Ctrl+T)',
    80, @TTagClick);
  BtnTExport := TB('Export…', 'export', 'Save edited copies of the photos in the tray',
    104, @ExportClick);
  { the editor's own: actual pixels (undo is under its tools) }
  Inc(X, 12);
  BtnZoom := TB('1:1', 'zoom100', 'Actual pixels / fit (1)', 64, @ZoomClick);
  BtnZoom.Visible := False;

  { the edit view gets its own properties toggle }
  LblName.Left := 116;
end;

procedure TMainForm.BuildRightPanel;
var
  L: TLabel;
  P, Q, R: TPanel;
  k: Integer;
begin
  PnlRight := TPanel.Create(Self);
  PnlRight.Parent := PnlLibrary;
  PnlRight.Align := alRight;
  PnlRight.Width := 300;
  PnlRight.BevelOuter := bvNone;
  PnlRight.Visible := False;
  PnlRight.ShowHint := True;

  RightPages := TPageControl.Create(Self);
  RightPages.Parent := PnlRight;
  RightPages.Align := alClient;
  RightPages.Images := TabIcons;
  RightPages.TabStop := False;

  TabProps := RightPages.AddTabSheet;
  TabProps.Caption := 'Properties';
  TabProps.ImageIndex := PzAddToImageList(TabIcons, 'info');
  LstProps := TListBox.Create(Self);
  LstProps.Parent := TabProps;
  LstProps.Align := alClient;
  LstProps.Style := lbOwnerDrawFixed;
  LstProps.ItemHeight := 38;
  LstProps.Color := TColor($2A2A2A);
  LstProps.OnDrawItem := @PropsDrawItem;
  LstProps.TabStop := False;

  TabTags := RightPages.AddTabSheet;
  TabTags.Caption := 'Tags';
  TabTags.ImageIndex := PzAddToImageList(TabIcons, 'tag');
  { as in Picasa: type a tag and press +, the tags of the photo below,
    Quick Tags at the bottom }
  P := TPanel.Create(Self);
  P.Parent := TabTags;
  P.Align := alTop;
  P.Height := 88;
  P.BevelOuter := bvNone;
  P.ParentColor := True;
  L := TLabel.Create(Self);
  L.Parent := P;
  L.SetBounds(8, 8, 270, 18);
  L.Caption := 'Type in a tag to add:';
  { the edit and its + share a row; aligned, so the + stays at the right edge }
  R := TPanel.Create(Self);
  R.Parent := P;
  R.SetBounds(0, 26, 300, 32);
  R.Align := alTop;
  R.BorderSpacing.Top := 26;
  R.BevelOuter := bvNone;
  R.ParentColor := True;
  BtnAddTag := AddButton(R, '', 0, 0, 34, @AddTagClick, 'plus');
  BtnAddTag.Align := alRight;
  BtnAddTag.BorderSpacing.Right := 8;
  EdTag := TEdit.Create(Self);
  EdTag.Parent := R;
  EdTag.Align := alClient;
  EdTag.BorderSpacing.Left := 8;
  EdTag.BorderSpacing.Right := 4;
  EdTag.TextHint := 'tag1, tag2…';
  EdTag.OnKeyPress := @EdTagKeyPress;
  BtnAddTag.Hint := 'Add the tag to the photos in the tray (Enter)';
  LblTagsIn := TLabel.Create(Self);
  LblTagsIn.Parent := P;
  LblTagsIn.SetBounds(8, 66, 276, 18);
  LblTagsIn.Align := alBottom;
  LblTagsIn.BorderSpacing.Left := 8;
  LblTagsIn.BorderSpacing.Bottom := 4;
  LblTagsIn.Caption := 'Tags in the selection:';

  Q := TPanel.Create(Self);
  Q.Parent := TabTags;
  Q.Align := alBottom;
  Q.Height := 36 + 5 * 32;
  Q.BevelOuter := bvNone;
  Q.ParentColor := True;
  L := TLabel.Create(Self);
  L.Parent := Q;
  L.SetBounds(8, 10, 200, 18);
  L.Caption := 'Quick Tags:';
  R := TPanel.Create(Self);
  R.Parent := Q;
  R.Align := alTop;
  R.Height := 32;
  R.BevelOuter := bvNone;
  R.ParentColor := True;
  L.Parent := R;
  L.Align := alClient;
  L.Layout := tlCenter;
  L.BorderSpacing.Left := 8;
  BtnQuickCfg := TSpeedButton.Create(Self);
  BtnQuickCfg.Parent := R;
  BtnQuickCfg.Width := 32;
  BtnQuickCfg.Align := alRight;
  BtnQuickCfg.BorderSpacing.Right := 8;
  BtnQuickCfg.Flat := True;
  BtnQuickCfg.Hint := 'Configure the Quick Tags';
  BtnQuickCfg.ShowHint := True;
  PzSetGlyph(BtnQuickCfg, 'gear');
  BtnQuickCfg.OnClick := @QuickCfgClick;
  for k := 0 to 9 do
  begin
    QuickBtns[k] := TSpeedButton.Create(Self);
    QuickBtns[k].Parent := Q;
    QuickBtns[k].SetBounds(8 + (k mod 2) * 140, 36 + (k div 2) * 32, 136, 28);
    QuickBtns[k].Tag := k;
    QuickBtns[k].ShowHint := True;
    QuickBtns[k].OnClick := @QuickTagClick;
  end;

  P := TPanel.Create(Self);
  P.Parent := TabTags;
  P.Align := alBottom;
  P.Height := 36;
  P.BevelOuter := bvNone;
  P.ParentColor := True;
  BtnRemoveTag := AddButton(P, 'Remove', 8, 4, 110, @RemoveTagClick, 'cancel');
  BtnRemoveTag.Hint := 'Remove the chosen tag from the photos in the tray (Delete)';

  LstTags := TListBox.Create(Self);
  LstTags.Parent := TabTags;
  LstTags.Align := alClient;
  LstTags.BorderSpacing.Left := 8;
  LstTags.BorderSpacing.Right := 8;
  LstTags.OnKeyDown := @LstTagsKeyDown;

  FQuickTags.StrictDelimiter := True;
  FQuickTags.Delimiter := ';';
  FQuickTags.DelimitedText := Settings.ReadString('tags', 'quick', '');
  while FQuickTags.Count < 10 do
    FQuickTags.Add('');
  RefreshQuickTags;
  RightPages.OnChange := @RightPagesChange;
end;

{ the tray holds the pinned photos and the selection; in the editor it is
  the photo being edited }
procedure TMainForm.TrayPhotos(L: TList);
var
  i: Integer;
  Sel: TList;
begin
  L.Clear;
  if FEditMode then
  begin
    { the editor's tray: the held photos and the one being edited }
    for i := 0 to Held.Count - 1 do
      L.Add(Held[i]);
    if (Cur <> nil) and not Cur.Held then
      L.Add(Cur);
    Exit;
  end;
  for i := 0 to Held.Count - 1 do
    L.Add(Held[i]);
  Sel := TList.Create;
  try
    Grid.SelectionList(Sel);
    for i := 0 to Sel.Count - 1 do
      if not TPzPhoto(Sel[i]).Held then
        L.Add(Sel[i]);
  finally
    Sel.Free;
  end;
end;

{ a photo's place among the photos the library shows in its folder }
function TMainForm.ShownPos(P: TPzPhoto): Integer;
var
  i: Integer;
begin
  Result := 1;
  for i := 0 to P.Index - 1 do
    if Grid.IsShown(P.Folder.Photo(i)) then
      Inc(Result);
end;

procedure TMainForm.SelectionChanged;
var
  L: TList;
  i: Integer;
  Bytes: Int64;
  T0, T1: Int64;
  P: TPzPhoto;
  Dates: string;
begin
  L := TList.Create;
  try
    TrayPhotos(L);
    Tray.SetPhotos(L);
    Bytes := 0;
    T0 := High(Int64);
    T1 := 0;
    for i := 0 to L.Count - 1 do
    begin
      P := TPzPhoto(L[i]);
      Inc(Bytes, P.Size);
      if P.Taken > 0 then
      begin
        T0 := Min(T0, P.Taken);
        T1 := Max(T1, P.Taken);
      end;
      if PnlRight.Visible and (i < 400) then
        Lib.RequestProbe(P); // EXIF for the properties list, in the background
    end;
    Dates := '';
    if T1 > 0 then
    begin
      Dates := FormatDateTime('mmm d, yyyy', UnixToDateTimeSafe(T0));
      if FormatDateTime('yyyymmdd', UnixToDateTimeSafe(T0)) <>
        FormatDateTime('yyyymmdd', UnixToDateTimeSafe(T1)) then
        Dates := Dates + ' – ' + FormatDateTime('mmm d, yyyy', UnixToDateTimeSafe(T1));
    end;
    if FEditMode and (Cur <> nil) then
      { Picasa's line in the edit view: where, when, how big, which of how many }
      LblSummary.Caption := Format(
        '%s  >  %s     %s     %d x %d pixels     %.1f MB     (%d of %d)%s',
        [Cur.Folder.Name, Cur.Name, FormatTaken(Cur.Taken), Cur.W,
        Cur.H, Cur.Size / 1048576, ShownPos(Cur),
        Max(Cur.Folder.ShownCount, ShownPos(Cur)),
        IfThen(Held.Count > 0, Format('     %d held', [Held.Count]), '')])
    else if L.Count = 0 then
      LblSummary.Caption :=
        'No selection — click, Ctrl+click or Shift+click photos; Hold keeps them here'
    else
      LblSummary.Caption := Format('%d picture%s     %s     %.1f MB on disk%s',
        [L.Count, IfThen(L.Count = 1, '', 's'), Dates, Bytes / 1048576,
        IfThen(Held.Count > 0, Format('     (%d held)', [Held.Count]), '')]);
  finally
    L.Free;
  end;
  if PnlRight.Visible then
  begin
    UpdateProps;
    UpdateTags;
  end;
  UpdateStatus;
end;

procedure TMainForm.QueueProps;
begin
  if FPropsQueued then
    Exit;
  FPropsQueued := True;
  Application.QueueAsyncCall(@DoQueuedProps, 0);
end;

procedure TMainForm.DoQueuedProps(Data: PtrInt);
begin
  FPropsQueued := False;
  UpdateProps;
end;

function FmtExposure(e: Single): string;
begin
  if e <= 0 then
    Result := ''
  else if e < 0.5 then
    Result := Format('1/%d s', [Round(1 / e)])
  else
    Result := FormatFloat('0.#', e) + ' s';
end;

procedure TMainForm.UpdateProps;
var
  L: TList;
  N, Pending, i, j, NTop: Integer;
  P: TPzPhoto;
  Bytes: Int64;
  Vals: TStringList;
  Chain: TPzChain;
  E: string;
  SceneL: TStringArray;
  SceneP: array[0..2] of Single;

  { the most common value and, for several photos, how many share it }
  procedure Field(const AName: string);
  var
    k, best: Integer;
    V: string;
  begin
    best := -1;
    for k := 0 to Vals.Count - 1 do
      if (Vals[k] <> '') and ((best < 0) or (PtrInt(Vals.Objects[k]) >
        PtrInt(Vals.Objects[best]))) then
        best := k;
    if best >= 0 then
    begin
      V := Vals[best];
      if N > 1 then
        V := V + Format('   (%d)', [PtrInt(Vals.Objects[best])]);
      LstProps.Items.Add(AName + #9 + V);
    end;
    Vals.Clear;
  end;

  { one date, or the earliest and latest of several }
  procedure DateRange(const AName: string; AFile: Boolean);
  var
    k, cnt: Integer;
    T, A, B: Int64;
  begin
    A := High(Int64);
    B := 0;
    cnt := 0;
    for k := 0 to NTop - 1 do
    begin
      if AFile then
        T := TPzPhoto(L[k]).MTime
      else
        T := TPzPhoto(L[k]).Taken;
      if T <= 0 then
        Continue;
      Inc(cnt);
      A := Min(A, T);
      B := Max(B, T);
    end;
    if cnt = 0 then
      Exit;
    if A = B then
      LstProps.Items.Add(AName + #9 + FormatTaken(A))
    else
      LstProps.Items.Add(AName + #9 + FormatDateTime('yyyy-mm-dd hh:nn',
        UnixToDateTimeSafe(A)) + ' – ' + FormatDateTime('yyyy-mm-dd hh:nn',
        UnixToDateTimeSafe(B)));
  end;

  procedure Add(const V: string);
  var
    k: Integer;
  begin
    if V = '' then
      Exit;
    k := Vals.IndexOf(V);
    if k < 0 then
      Vals.AddObject(V, TObject(PtrInt(1)))
    else
      Vals.Objects[k] := TObject(PtrInt(Vals.Objects[k]) + 1);
  end;

begin
  if not PnlRight.Visible then
    Exit;
  L := TList.Create;
  Vals := TStringList.Create;
  Vals.CaseSensitive := True;
  LstProps.Items.BeginUpdate;
  try
    LstProps.Items.Clear;
    TrayPhotos(L);
    N := L.Count;
    if N = 0 then
    begin
      LstProps.Items.Add('Properties' + #9 + 'nothing selected');
      Exit;
    end;
    NTop := Min(N, 2000);
    Pending := 0;
    Bytes := 0;
    for i := 0 to N - 1 do
      Inc(Bytes, TPzPhoto(L[i]).Size);
    if N > 1 then
      LstProps.Items.Add('Selection' + #9 + Format('%d photos, %.1f MB',
        [N, Bytes / 1048576]))
    else
    begin
      P := TPzPhoto(L[0]);
      LstProps.Items.Add('File name' + #9 + P.Name);
      LstProps.Items.Add('File size' + #9 + Format('%.1f MB  (%d bytes)',
        [P.Size / 1048576, P.Size]));
    end;
    for i := 0 to NTop - 1 do
    begin
      P := TPzPhoto(L[i]);
      P.Folder.EnsureIni;
      if P.MetaState <> 2 then
        Inc(Pending);
    end;
    { what CLIP sees in it, for a single photo }
    if (N = 1) and (ClipIdx <> nil) and ClipIdx.LabelsReady then
    begin
      SceneL := ClipIdx.SceneLabels(TPzPhoto(L[0]).Id, 3, SceneP);
      E := '';
      for i := 0 to High(SceneL) do
        if (i = 0) or (SceneP[i] >= 0.08) then
          E := E + IfThen(E <> '', ', ', '') + Format('%s (%.0f%%)',
            [SceneL[i], SceneP[i] * 100]);
      if E <> '' then
        LstProps.Items.Add('Looks like' + #9 + E);
    end;
    { the captioner's description, for a single photo }
    if (N = 1) and (TPzPhoto(L[0]).Scene <> '') then
      LstProps.Items.Add('Scene' + #9 + TPzPhoto(L[0]).Scene);
    for i := 0 to NTop - 1 do Add(TPzPhoto(L[i]).Folder.Path);
    Field('Location');
    for i := 0 to NTop - 1 do
    begin
      P := TPzPhoto(L[i]);
      E := UpperCase(Copy(ExtractFileExt(P.Name), 2, 10));
      if P.IsRaw then
        E := E + ' (camera raw)';
      Add(E);
    end;
    Field('Format');
    for i := 0 to NTop - 1 do
      with TPzPhoto(L[i]) do
        if W > 0 then
          Add(Format('%d x %d pixels  (%.1f MP)', [W, H, W * H / 1e6]));
    Field('Dimensions');
    for i := 0 to NTop - 1 do
      with TPzPhoto(L[i]) do
        if MetaState = 2 then Add(Make)
        else
          Add('');
    Field('Camera make');
    for i := 0 to NTop - 1 do
      with TPzPhoto(L[i]) do
        if MetaState = 2 then Add(Model)
        else
          Add(Camera);
    Field('Camera model');
    for i := 0 to NTop - 1 do Add(TPzPhoto(L[i]).Lens);
    Field('Lens');
    DateRange('Camera date', False);
    DateRange('File date (UTC)', True);
    for i := 0 to NTop - 1 do
      with TPzPhoto(L[i]) do
        if Focal > 0 then Add(FormatFloat('0.#', Focal) + ' mm');
    Field('Focal length');
    for i := 0 to NTop - 1 do Add(FmtExposure(TPzPhoto(L[i]).Exposure));
    Field('Exposure time');
    for i := 0 to NTop - 1 do
      with TPzPhoto(L[i]) do
        if FNumber > 0 then Add('f/' + FormatFloat('0.0', FNumber));
    Field('F number');
    for i := 0 to NTop - 1 do
      with TPzPhoto(L[i]) do
        if ISO > 0 then Add(FormatFloat('0', ISO));
    Field('ISO');
    for i := 0 to NTop - 1 do Add(TPzPhoto(L[i]).Caption);
    Field('Caption');
    for i := 0 to NTop - 1 do
      Add(StringReplace(TPzPhoto(L[i]).Keywords, ',', ', ', [rfReplaceAll]));
    Field('Tags');
    for i := 0 to NTop - 1 do Add(IfThen(TPzPhoto(L[i]).Star, 'Yes', 'No'));
    Field('Starred');
    for i := 0 to NTop - 1 do
    begin
      Chain := ParseChain(TPzPhoto(L[i]).Filters);
      E := '';
      for j := 0 to High(Chain) do
        E := E + IfThen(E = '', '', ', ') + Chain[j].Name;
      Add(IfThen(E = '', 'none', E));
    end;
    Field('Edits (filters)');
    for i := 0 to NTop - 1 do
      with TPzPhoto(L[i]) do
        Add(IfThen(Rotate = 0, 'none', IntToStr(Rotate * 90) + '° clockwise'));
    Field('Rotation');
    if Pending > 0 then
      LstProps.Items.Add('EXIF' + #9 + Format('reading %d of %d photos…',
        [Pending, NTop]));
  finally
    LstProps.Items.EndUpdate;
    Vals.Free;
    L.Free;
  end;
end;

procedure TMainForm.PropsDrawItem(Control: TWinControl; Index: Integer;
  ARect: TRect; State: TOwnerDrawState);
var
  C: TCanvas;
  S, AName, AVal: string;
  k: Integer;
begin
  C := LstProps.Canvas;
  S := LstProps.Items[Index];
  k := Pos(#9, S);
  AName := Copy(S, 1, k - 1);
  AVal := Copy(S, k + 1, MaxInt);
  C.Brush.Color := TColor($2A2A2A);
  C.FillRect(ARect);
  C.Pen.Color := TColor($3A3A3A);
  C.Line(ARect.Left + 6, ARect.Bottom - 1, ARect.Right - 6, ARect.Bottom - 1);
  C.Brush.Style := bsClear;
  C.Font.Height := -11;
  C.Font.Style := [fsBold];
  C.Font.Color := TColor($9A9A9A);
  C.TextOut(ARect.Left + 8, ARect.Top + 3, AName);
  C.Font.Style := [];
  C.Font.Height := -13;
  C.Font.Color := TColor($E6E6E6);
  C.TextRect(Rect(ARect.Left + 14, ARect.Top + 18, ARect.Right - 4, ARect.Bottom - 2),
    ARect.Left + 14, ARect.Top + 18, AVal);
  C.Brush.Style := bsSolid;
end;

procedure TMainForm.UpdateTags;
var
  L: TList;
  i, k, j: Integer;
  T: TStringList;
begin
  if not PnlRight.Visible then
    Exit;
  L := TList.Create;
  FTagNames.Clear;
  FTagNames.CaseSensitive := False;
  try
    TrayPhotos(L);
    for i := 0 to L.Count - 1 do
    begin
      TPzPhoto(L[i]).Folder.EnsureIni;
      T := SplitTags(TPzPhoto(L[i]).Keywords);
      try
        for k := 0 to T.Count - 1 do
        begin
          j := FTagNames.IndexOf(T[k]);
          if j < 0 then
            FTagNames.AddObject(T[k], TObject(PtrInt(1)))
          else
            FTagNames.Objects[j] := TObject(PtrInt(FTagNames.Objects[j]) + 1);
        end;
      finally
        T.Free;
      end;
    end;
    LstTags.Items.BeginUpdate;
    LstTags.Items.Clear;
    for i := 0 to FTagNames.Count - 1 do
      LstTags.Items.Add(Format('%s     (%d of %d)',
        [FTagNames[i], PtrInt(FTagNames.Objects[i]), L.Count]));
    LstTags.Items.EndUpdate;
    BtnAddTag.Enabled := L.Count > 0;
    BtnRemoveTag.Enabled := (L.Count > 0) and (FTagNames.Count > 0);
    if L.Count = 0 then
      LblTagsIn.Caption := 'No photo selected'
    else if L.Count = 1 then
      LblTagsIn.Caption := 'Tags in ' + TPzPhoto(L[0]).Name + ':'
    else
      LblTagsIn.Caption := Format('Tags in %d photos:', [L.Count]);
    RefreshQuickTags;
  finally
    L.Free;
  end;
end;

procedure TMainForm.ApplyTag(const ATag: string; AAdd: Boolean);
var
  L: TList;
  i, k: Integer;
  T: TStringList;
  P: TPzPhoto;
  Chg: Boolean;
begin
  L := TList.Create;
  try
    TrayPhotos(L);
    for i := 0 to L.Count - 1 do
    begin
      P := TPzPhoto(L[i]);
      P.Folder.EnsureIni;
      T := SplitTags(P.Keywords);
      T.CaseSensitive := False;
      try
        k := T.IndexOf(ATag);
        Chg := False;
        if AAdd and (k < 0) then
        begin
          T.Add(ATag);
          Chg := True;
        end
        else if not AAdd and (k >= 0) then
        begin
          T.Delete(k);
          Chg := True;
        end;
        if Chg then
        begin
          P.Keywords := JoinTags(T);
          EditsChanged(P);
        end;
      finally
        T.Free;
      end;
    end;
  finally
    L.Free;
  end;
  UpdateTags;
  UpdateProps;
end;

procedure TMainForm.AddTagClick(Sender: TObject);
var
  T: TStringList;
  i: Integer;
begin
  T := SplitTags(EdTag.Text);
  try
    for i := 0 to T.Count - 1 do
      ApplyTag(T[i], True);
  finally
    T.Free;
  end;
  EdTag.Clear;
end;

procedure TMainForm.RemoveTagClick(Sender: TObject);
begin
  if (LstTags.ItemIndex >= 0) and (LstTags.ItemIndex < FTagNames.Count) then
    ApplyTag(FTagNames[LstTags.ItemIndex], False);
end;

procedure TMainForm.EdTagKeyPress(Sender: TObject; var Key: Char);
begin
  if Key = #13 then
  begin
    AddTagClick(nil);
    Key := #0;
  end;
end;

procedure TMainForm.PinClick(Sender: TObject);
var
  L: TList;
  i: Integer;
begin
  L := TList.Create;
  try
    if FEditMode then
    begin
      if Cur <> nil then
        L.Add(Cur);
    end
    else
      Grid.SelectionList(L);
    for i := 0 to L.Count - 1 do
      if not TPzPhoto(L[i]).Held then
      begin
        TPzPhoto(L[i]).Held := True;
        Held.Add(L[i]);
      end;
  finally
    L.Free;
  end;
  SelectionChanged;
end;

procedure TMainForm.ClearSelClick(Sender: TObject);
var
  i: Integer;
begin
  for i := 0 to Held.Count - 1 do
    TPzPhoto(Held[i]).Held := False;
  Held.Clear;
  Grid.ClearSelection;
  SelectionChanged;
end;

procedure TMainForm.TStarClick(Sender: TObject);
var
  L: TList;
begin
  L := TList.Create;
  try
    TrayPhotos(L);
    StarList(L);
  finally
    L.Free;
  end;
end;

procedure TMainForm.TRotLClick(Sender: TObject);
var
  L: TList;
begin
  L := TList.Create;
  try
    TrayPhotos(L);
    RotateList(L, -1);
  finally
    L.Free;
  end;
end;

procedure TMainForm.TRotRClick(Sender: TObject);
var
  L: TList;
begin
  L := TList.Create;
  try
    TrayPhotos(L);
    RotateList(L, 1);
  finally
    L.Free;
  end;
end;

procedure TMainForm.TTagClick(Sender: TObject);
begin
  PnlRight.Visible := True;
  RightPages.ActivePage := TabTags;
  SyncPanelButtons;
  SelectionChanged;
  EdTag.SetFocus;
end;

procedure TMainForm.ShowPanelClick(Sender: TObject);
var
  B: TSpeedButton;
begin
  B := TSpeedButton(Sender);
  PnlRight.Visible := B.Down;
  if B = BtnShowTags then
    RightPages.ActivePage := TabTags
  else
    RightPages.ActivePage := TabProps;
  SyncPanelButtons;
  if PnlRight.Visible then
    SelectionChanged;
end;

{ the four toggles (library bar and editor top bar) show one state }
procedure TMainForm.SyncPanelButtons;
var
  V, T: Boolean;
begin
  V := PnlRight.Visible;
  T := RightPages.ActivePage = TabTags;
  BtnShowProps.Down := V and not T;
  BtnShowTags.Down := V and T;
end;

procedure TMainForm.RightPagesChange(Sender: TObject);
begin
  SyncPanelButtons;
end;

procedure TMainForm.TrayPick(Sender: TObject; P: TPzPhoto);
begin
  if FEditMode then
  begin
    ShowPhoto(P);
    Exit;
  end;
  if Grid.IsShown(P) and (P.Folder <> nil) and P.Folder.Visible then
    Grid.EnsureVisible(P);
end;

{ ---------------- Picasa's edit-view tiles, caption, histogram, quick tags ---------------- }

function TMainForm.AddTile(AParent: TWinControl; const ACaption, AIcon, AHint: string;
  X, Y: Integer; H: TNotifyEvent): TSpeedButton;
var
  Bmp: TBitmap;
begin
  Result := TSpeedButton.Create(Self);
  Result.Parent := AParent;
  Result.SetBounds(X, Y, 80, 72);
  Result.Caption := ACaption;
  Result.Layout := blGlyphTop;
  Result.Spacing := 4;
  Result.Flat := True;
  Result.Font.Height := -11;
  Result.Font.Color := clPzHeader;
  Result.Hint := AHint;
  Result.ShowHint := True;
  Result.OnClick := H;
  Bmp := PzIconBitmap(AIcon, 2 * PzIconSize - 8);
  if Bmp <> nil then
    try
      Result.Glyph.Assign(Bmp);
    finally
      Bmp.Free;
    end;
end;

procedure TMainForm.StraightenClick(Sender: TObject);
begin
  { the slider and a levelling grid only while straightening }
  if BtnStraighten.Down then
    PnlStraighten.Top := 157; // right under the tiles, above Fill Light
  PnlStraighten.Visible := BtnStraighten.Down;
  Viewer.ShowGrid := BtnStraighten.Down;
  if BtnStraighten.Down and (Viewer.Mode = vmCrop) then
    CropCancelClick(nil);
end;

procedure TMainForm.SaveCaption;
begin
  if (Cur = nil) or (EdCaption.Text = Cur.Caption) then
    Exit;
  Cur.Folder.EnsureIni;
  Cur.Caption := EdCaption.Text;
  EditsChanged(Cur);
end;

procedure TMainForm.CaptionKeyPress(Sender: TObject; var Key: Char);
begin
  if Key = #13 then
  begin
    SaveCaption;
    Viewer.SetFocus;
    Key := #0;
  end
  else if Key = #27 then
  begin
    if Cur <> nil then
      EdCaption.Text := Cur.Caption;
    Viewer.SetFocus;
    Key := #0;
  end;
end;

procedure TMainForm.CaptionExit(Sender: TObject);
begin
  SaveCaption;
end;

procedure TMainForm.UpdateHistInfo;
var
  S: string;
begin
  Hist.Lines.Clear;
  if Cur = nil then
  begin
    Hist.Invalidate;
    Exit;
  end;
  if Cur.MetaState = 2 then
  begin
    Hist.Lines.Add(Trim(Cur.Make + '  ' + Cur.Model));
    S := FmtExposure(Cur.Exposure);
    if Cur.FNumber > 0 then
      S := S + '   f/' + FormatFloat('0.0', Cur.FNumber);
    if Cur.ISO > 0 then
      S := S + '   ISO ' + FormatFloat('0', Cur.ISO);
    Hist.Lines.Add(Trim(S));
    if Cur.Focal > 0 then
      Hist.Lines.Add('Focal length: ' + FormatFloat('0.#', Cur.Focal) + ' mm');
    if Cur.Lens <> '' then
      Hist.Lines.Add(Cur.Lens);
  end
  else
    Hist.Lines.Add(Cur.Camera);
  Hist.Lines.Add(Format('%d x %d pixels   %.1f MB', [Cur.W, Cur.H, Cur.Size / 1048576]));
  Hist.Invalidate;
end;

procedure TMainForm.RefreshQuickTags;
var
  k, i, n: Integer;
  L: TList;
  T: TStringList;
  All: Boolean;
begin
  L := TList.Create;
  try
    TrayPhotos(L);
    for k := 0 to 9 do
    begin
      if FQuickTags[k] = '' then
      begin
        QuickBtns[k].Caption := '?';
        QuickBtns[k].Hint := 'Click to choose a tag for this button';
        QuickBtns[k].Font.Style := [];
        Continue;
      end;
      QuickBtns[k].Caption := FQuickTags[k];
      { bold when every photo in the tray already has it }
      All := L.Count > 0;
      n := 0;
      for i := 0 to L.Count - 1 do
      begin
        T := SplitTags(TPzPhoto(L[i]).Keywords);
        T.CaseSensitive := False;
        if T.IndexOf(FQuickTags[k]) >= 0 then
          Inc(n)
        else
          All := False;
        T.Free;
      end;
      if All then
        QuickBtns[k].Font.Style := [fsBold]
      else
        QuickBtns[k].Font.Style := [];
      QuickBtns[k].Hint := Format(
        'Toggle "%s" on the photos in the tray (%d of %d have it)',
        [FQuickTags[k], n, L.Count]);
    end;
  finally
    L.Free;
  end;
end;

procedure TMainForm.SaveQuickTags;
begin
  FQuickTags.StrictDelimiter := True;
  FQuickTags.Delimiter := ';';
  Settings.WriteString('tags', 'quick', FQuickTags.DelimitedText);
end;

procedure TMainForm.QuickTagClick(Sender: TObject);
var
  k, i: Integer;
  S: string;
  L: TList;
  T: TStringList;
  All: Boolean;
begin
  k := TSpeedButton(Sender).Tag;
  if FQuickTags[k] = '' then
  begin
    S := '';
    if InputQuery('Quick Tag', 'Tag for this button:', S) and (Trim(S) <> '') then
    begin
      FQuickTags[k] := StringReplace(Trim(S), ',', ' ', [rfReplaceAll]);
      SaveQuickTags;
      RefreshQuickTags;
    end;
    Exit;
  end;
  { like Picasa: add the tag, or take it off when every photo has it }
  L := TList.Create;
  try
    TrayPhotos(L);
    All := L.Count > 0;
    for i := 0 to L.Count - 1 do
    begin
      TPzPhoto(L[i]).Folder.EnsureIni;
      T := SplitTags(TPzPhoto(L[i]).Keywords);
      T.CaseSensitive := False;
      All := All and (T.IndexOf(FQuickTags[k]) >= 0);
      T.Free;
    end;
    if L.Count > 0 then
      ApplyTag(FQuickTags[k], not All);
  finally
    L.Free;
  end;
end;

procedure TMainForm.QuickCfgClick(Sender: TObject);
var
  F: TForm;
  M: TMemo;
  B1, B2: TButton;
  L: TLabel;
  i: Integer;
begin
  F := TForm.CreateNew(nil);
  try
    F.Caption := 'Configure Quick Tags';
    F.Width := 320;
    F.Height := 340;
    F.Position := poOwnerFormCenter;
    L := TLabel.Create(F);
    L.Parent := F;
    L.SetBounds(10, 8, 300, 18);
    L.Caption := 'One tag per line, up to ten:';
    M := TMemo.Create(F);
    M.Parent := F;
    M.SetBounds(10, 30, 300, 250);
    for i := 0 to 9 do
      M.Lines.Add(FQuickTags[i]);
    B1 := TButton.Create(F);
    B1.Parent := F;
    B1.SetBounds(130, 292, 84, 30);
    B1.Caption := 'OK';
    B1.ModalResult := mrOk;
    B1.Default := True;
    B2 := TButton.Create(F);
    B2.Parent := F;
    B2.SetBounds(222, 292, 84, 30);
    B2.Caption := 'Cancel';
    B2.ModalResult := mrCancel;
    B2.Cancel := True;
    if F.ShowModal = mrOk then
    begin
      for i := 0 to 9 do
        if i < M.Lines.Count then
          FQuickTags[i] := StringReplace(Trim(M.Lines[i]), ',', ' ', [rfReplaceAll])
        else
          FQuickTags[i] := '';
      SaveQuickTags;
      RefreshQuickTags;
    end;
  finally
    F.Free;
  end;
end;

procedure TMainForm.LstTagsKeyDown(Sender: TObject; var Key: Word; Shift: TShiftState);
begin
  if Key = VK_DELETE then
  begin
    RemoveTagClick(nil);
    Key := 0;
  end;
end;

{ ---------------- 1:1 view: hand cursors, double-click, click, wheel ---------------- }

const
  crPzHand = 21;
  crPzGrab = 22;

procedure TMainForm.MakeCursors;

  function Make(const AIcon: string; ID: TCursor): Boolean;
  var
    Bmp: TBitmap;
    CI: TCursorImage;
  begin
    Result := False;
    Bmp := PzIconBitmap(AIcon, 32);
    if Bmp = nil then
      Exit;
    CI := TCursorImage.Create;
    try
      CI.Assign(Bmp);
      CI.HotSpot := Point(Bmp.Width div 2, Bmp.Height div 2);
      Screen.Cursors[ID] := CI.ReleaseHandle;
      Result := True;
    except
      Result := False;
    end;
    CI.Free;
    Bmp.Free;
  end;

begin
  if Make('hand', crPzHand) then
    Viewer.HandCursor := crPzHand
  else
    Viewer.HandCursor := crHandPoint;
  if Make('grab', crPzGrab) then
    Viewer.GrabCursor := crPzGrab
  else
    Viewer.GrabCursor := crSizeAll;
end;

procedure TMainForm.ViewerZoomAt(Sender: TObject; NX, NY: Double);
begin
  if (Cur = nil) or Viewer.Zoom100 then
    Exit;
  Viewer.SetZoomCenter(NX, NY);
  ZoomClick(Viewer);
end;

procedure TMainForm.ViewerUnzoom(Sender: TObject);
begin
  if Viewer.Zoom100 then
    ZoomClick(Viewer);
end;

procedure TMainForm.ViewerWheel(Sender: TObject; Delta: Integer);
begin
  if Viewer.Mode = vmNormal then
    Navigate(Delta);
end;

{ ---------------- context menus: photos, the photo view, albums ---------------- }

function TMainForm.AddMI(AMenu: TPopupMenu; const ACaption, AIcon, AKeys: string;
  H: TNotifyEvent): TMenuItem;
var
  Bmp: TBitmap;
begin
  Result := TMenuItem.Create(AMenu);
  if ACaption = '-' then
  begin
    Result.Caption := '-';
    AMenu.Items.Add(Result);
    Exit;
  end;
  Result.Caption := ACaption;
  Result.OnClick := H;
  if AKeys <> '' then
    Result.ShortCut := TextToShortCut(AKeys); // shown only: the menus are not attached
  if AIcon <> '' then
  begin
    Bmp := PzIconBitmap(AIcon, 16);
    if Bmp <> nil then
      try
        Result.Bitmap.Assign(Bmp);
      finally
        Bmp.Free;
      end;
  end;
  AMenu.Items.Add(Result);
end;

{ ---------------- the main menu ----------------
  Most of what the buttons do, in one place. The items carry no shortcuts:
  attached to the window they would fire everywhere (Del or Space in the
  search box); the keys stay with FormKeyDown and Help lists them. }

const
  { MenuToolClick tags: 100 + an effect's index in FEffNames }
  MT_CROP = 1;
  MT_STRAIGHTEN = 2;
  MT_PICKER = 3;
  MT_DENOISE = 20;
  MT_DEBLUR = 21;
  MT_LENS = 22;
  MT_REMOVE = 23;
  MT_UPSCALE = 24;
  MT_FACES = 25;
  MT_EFFECT = 100;

procedure TMainForm.BuildMainMenu;
var
  M: TMenuItem;

  function Top(const ACaption: string): TMenuItem;
  begin
    Result := TMenuItem.Create(MainMenu1);
    Result.Caption := ACaption;
    Result.OnClick := @MainMenuOpen;
    MainMenu1.Items.Add(Result);
  end;

  function Item(AParent: TMenuItem; const ACaption, AIcon: string;
    H: TNotifyEvent; ATag: Integer = 0): TMenuItem;
  var
    Bmp: TBitmap;
  begin
    Result := TMenuItem.Create(AParent);
    Result.Caption := ACaption;
    Result.OnClick := H;
    Result.Tag := ATag;
    if AIcon <> '' then
    begin
      Bmp := PzIconBitmap(AIcon, 16);
      if Bmp <> nil then
        try
          Result.Bitmap.Assign(Bmp);
        finally
          Bmp.Free;
        end;
    end;
    AParent.Add(Result);
  end;

  procedure Sep(AParent: TMenuItem);
  begin
    Item(AParent, '-', '', nil);
  end;

  function Check(AParent: TMenuItem; const ACaption: string; ATag: Integer): TMenuItem;
  begin
    Result := Item(AParent, ACaption, '', @MenuToggleClick, ATag);
    Result.ShowAlwaysCheckable := True;
  end;

  function Effect(AParent: TMenuItem; const ACaption, AName: string): TMenuItem;
  begin
    Result := Item(AParent, ACaption, AName, @MenuToolClick, MT_EFFECT +
      FEffNames.IndexOf(AName));
  end;

begin
  MainMenu1 := TMainMenu.Create(Self);
  Menu := MainMenu1;

  M := Top('&File');
  Item(M, 'Add Folder to Library…', 'addfolder', @AddFolderClick);
  Item(M, 'Export…', 'export', @ExportClick);
  Sep(M);
  MmModels := Item(M, 'AI Models…', 'gear', @ModelsClick);
  MmModels.Visible := PzAIAvailable;
  Sep(M);
  Item(M, 'Quit', '', @QuitClick);

  M := Top('&Edit');
  Item(M, 'Undo', 'undo', @UndoClick);
  Item(M, 'Redo', 'redo', @RedoClick);
  Item(M, 'Undo All Edits', 'undoall', @MUndoAllClick);
  Sep(M);
  Item(M, 'Copy Edits', '', @MCopyEditsClick);
  Item(M, 'Paste Edits', '', @MPasteEditsClick);
  Sep(M);
  Item(M, 'Select All in Folder', 'library', @MSelectAllClick);
  Item(M, 'Hold in Tray', 'pin', @PinClick);
  Item(M, 'Clear Tray and Selection', 'clearsel', @ClearSelClick);

  M := Top('&View');
  Item(M, 'Library', 'library', @BackClick);
  Item(M, 'Open in Editor', 'zoom100', @MOpenClick);
  Item(M, 'Actual Pixels (1:1)', 'zoom100', @MZoomClick);
  Sep(M);
  Item(M, 'Properties', 'info', @MPropsClick);
  Item(M, 'Tags', 'tag', @MTagsPanelClick);
  Sep(M);
  MmStarred := Check(M, 'Starred Photos Only', 1);
  MmHidden := Check(M, 'Show Hidden Photos', 2);
  MmRaw := Check(M, 'RAW: Use Camera Preview', 3);
  MmSmart := Check(M, 'Smart Search', 4);

  M := Top('&Photo');
  Item(M, 'Star / Unstar', 'star', @TStarClick);
  Item(M, 'Rotate Clockwise', 'rotright', @TRotRClick);
  Item(M, 'Rotate Counter-clockwise', 'rotleft', @TRotLClick);
  Item(M, 'Add Tag…', 'tag', @TTagClick);
  Item(M, 'Hide / Unhide', 'hide', @MHideClick);
  Item(M, 'Merge Bracketed Photos to HDR…', 'hdrmerge', @MergeHDRClick);
  Item(M, 'Make 3-D Model from Selected Photos…', '', @Make3DClick);
  Item(M, '3-D Viewer…', '', @View3DClick);
  Sep(M);
  Item(M, 'Open with Default Application', '', @MDefaultAppClick);
  Item(M, 'Show in File Manager', 'folder', @MShowFileClick);
  Item(M, 'Copy File Path', '', @MCopyPathClick);
  Item(M, 'Delete from Disk…', 'trash', @MDeleteClick);

  M := Top('F&ix');
  Item(M, 'Crop', 'crop', @MenuToolClick, MT_CROP);
  Item(M, 'Straighten', 'straighten', @MenuToolClick, MT_STRAIGHTEN);
  Effect(M, 'I''m Feeling Lucky', 'enhance');
  Effect(M, 'Auto Contrast', 'autolight');
  Effect(M, 'Auto Color', 'autocolor');
  Sep(M);
  Item(M, 'Neutral Color Picker', 'picker', @MenuToolClick, MT_PICKER);
  Sep(M);
  Effect(M, 'Black and White', 'bw');
  Effect(M, 'Sepia', 'sepia');
  Effect(M, 'Warmify', 'warm');

  M := Top('&AI');
  Item(M, 'Denoise', 'denoise', @MenuToolClick, MT_DENOISE);
  Item(M, 'Deblur', 'deblur', @MenuToolClick, MT_DEBLUR);
  Item(M, 'Lens Blur', 'lensblur', @MenuToolClick, MT_LENS);
  Item(M, 'Remove a Person or Thing', 'remove', @MenuToolClick, MT_REMOVE);
  Item(M, 'Upscale', 'upscale', @MenuToolClick, MT_UPSCALE);
  Item(M, 'Restore Faces', 'facerestore', @MenuToolClick, MT_FACES);
  Sep(M);
  Item(M, 'Find Faces', 'people', @MFacesClick);
  Item(M, 'Describe Scene', 'search', @MDescribeClick);
  Item(M, 'Stop Finding Faces / Describing', 'cancel', @MAIStopClick);
  Sep(M);
  Item(M, 'AI Models…', 'gear', @ModelsClick);

  M := Top('&Help');
  Item(M, 'Keyboard Shortcuts', '', @HelpKeysClick);
  Item(M, 'About Pizzicato', '', @HelpAboutClick);
end;

{ a menu opens: its checks show the current state, and what needs a photo
  (or the editor) is greyed out without one }
procedure TMainForm.MainMenuOpen(Sender: TObject);
var
  M: TMenuItem;
  i: Integer;
  HasPhoto, Edit: Boolean;
begin
  M := TMenuItem(Sender);
  HasPhoto := (FEditMode and (Cur <> nil)) or (not FEditMode and (Grid.Selected <> nil));
  Edit := FEditMode and (Cur <> nil);
  MmStarred.Checked := ChkStar.Down;
  MmHidden.Checked := ChkHidden.Down;
  MmRaw.Checked := ChkRawPreview.Checked;
  MmSmart.Checked := ChkSmart.Down;
  for i := 0 to M.Count - 1 do
    with M.Items[i] do
      if (Caption = 'Undo') or (Caption = 'Redo') then
        Enabled := Edit
      else if (Caption = 'Library') or (Caption = 'Actual Pixels (1:1)') then
        Enabled := FEditMode
      else if Caption = 'Open in Editor' then
        Enabled := not FEditMode and (Grid.Selected <> nil)
      else if Caption = '3-D Viewer…' then
        Enabled := True
      else if (M.Caption = '&Photo') or (M.Caption = 'F&ix') or
        ((M.Caption = '&AI') and (Tag >= MT_DENOISE)) or
        (Caption = 'Undo All Edits') or (Caption = 'Copy Edits') or
        (Caption = 'Paste Edits') or (Caption = 'Find Faces') or
        (Caption = 'Describe Scene') or (Caption = 'Export…') then
        Enabled := HasPhoto;
end;

procedure TMainForm.MenuToggleClick(Sender: TObject);
begin
  case TComponent(Sender).Tag of
    1: begin
      ChkStar.Down := not ChkStar.Down;
      StarChange(ChkStar);
    end;
    2: begin
      ChkHidden.Down := not ChkHidden.Down;
      HiddenChange(ChkHidden);
    end;
    3: ChkRawPreview.Checked := not ChkRawPreview.Checked; // OnChange does the rest
    4: begin
      ChkSmart.Down := not ChkSmart.Down;
      SmartClick(ChkSmart);
    end;
  end;
end;

{ an editing tool from the menu: opens the selected photo in the editor if
  need be, shows the tool's tab and starts it as its tile would }
procedure TMainForm.MenuToolClick(Sender: TObject);
var
  T: Integer;
begin
  T := TComponent(Sender).Tag;
  if not FEditMode then
    MOpenClick(nil);
  if not FEditMode or (Cur = nil) then
    Exit;
  if T >= MT_EFFECT then
  begin
    if AnsiIndexStr(FEffNames[T - MT_EFFECT], ['bw', 'sepia', 'warm']) >= 0 then
      Pages.ActivePage := TabEffects
    else
      Pages.ActivePage := TabBasic;
    AppendFilter(FEffNames[T - MT_EFFECT], []);
    Exit;
  end;
  case T of
    MT_CROP: begin
      Pages.ActivePage := TabBasic;
      CropClick(nil);
    end;
    MT_STRAIGHTEN: begin
      Pages.ActivePage := TabBasic;
      BtnStraighten.Down := not BtnStraighten.Down;
      StraightenClick(nil);
    end;
    MT_PICKER: begin
      Pages.ActivePage := TabTuning;
      PickClick(nil);
    end;
    MT_DENOISE, MT_DEBLUR, MT_LENS, MT_REMOVE, MT_UPSCALE, MT_FACES: begin
      Pages.ActivePage := TabAI;
      case T of
        MT_DENOISE: DenoiseTileClick(nil);
        MT_DEBLUR: DeblurTileClick(nil);
        MT_LENS: LensTileClick(nil);
        MT_UPSCALE: UpscaleTileClick(nil);
        MT_FACES: FaceTileClick(nil);
        else
          RemoveTileClick(nil);
      end;
    end;
  end;
end;

procedure TMainForm.MTagsPanelClick(Sender: TObject);
begin
  PnlRight.Visible := True;
  RightPages.ActivePage := TabTags;
  SyncPanelButtons;
  SelectionChanged;
end;

procedure TMainForm.QuitClick(Sender: TObject);
begin
  Close;
end;

procedure TMainForm.HelpKeysClick(Sender: TObject);
begin
  MessageDlg('Keyboard Shortcuts',
    'Library and editor' + LineEnding +
    '  Ctrl+8          star / unstar the photos in the tray' + LineEnding +
    '  Ctrl+] / Ctrl+[  rotate clockwise / counter-clockwise' +
    LineEnding + '  Ctrl+T          add a tag' + LineEnding +
    '  Del             delete from disk (asks first)' + LineEnding +
    '  Enter           open the selected photo in the editor' +
    LineEnding + LineEnding + 'Editor' + LineEnding +
    '  Ctrl+Z / Ctrl+Y  undo / redo' + LineEnding +
    '  Right, Space, Page Down   next photo' + LineEnding +
    '  Left, Backspace, Page Up  previous photo' + LineEnding +
    '  1               actual pixels (1:1) / fit' + LineEnding +
    '  double-click    on the photo: 1:1 there / fit' + LineEnding +
    '  Enter           apply the crop' + LineEnding +
    '  Esc             leave 1:1, cancel the tool, or back to the library',
    mtInformation, [mbOK], 0);
end;

procedure TMainForm.HelpAboutClick(Sender: TObject);
begin
  MessageDlg('About Pizzicato',
    'Pizzicato: a fast photo manager in the spirit of Picasa.' +
    LineEnding + 'Edits are kept in .picasa.ini (or .pizzi.ini); your photos are never changed.'
    + LineEnding + LineEnding + 'AI tools: ' + IfThen(PzAIAvailable,
    'built in (MNN), models from AI Models…', 'not in this build (make AI=1)'),
    mtInformation, [mbOK], 0);
end;

procedure TMainForm.BuildMenus;
begin
  { a photo in the library grid }
  PmPhoto := TPopupMenu.Create(Self);
  MiOpen := AddMI(PmPhoto, 'Open in Editor', 'zoom100', 'Enter', @MOpenClick);
  AddMI(PmPhoto, 'Open with Default Application', '', '', @MDefaultAppClick);
  AddMI(PmPhoto, '-', '', '', nil);
  AddMI(PmPhoto, 'Star / Unstar', 'star', 'Ctrl+8', @MStarClick);
  AddMI(PmPhoto, 'Rotate Clockwise', 'rotright', 'Ctrl+]', @MRotRClick);
  AddMI(PmPhoto, 'Rotate Counter-clockwise', 'rotleft', 'Ctrl+[', @MRotLClick);
  AddMI(PmPhoto, 'Add Tag…', 'tag', 'Ctrl+T', @TTagClick);
  AddMI(PmPhoto, 'Hold in Tray', 'pin', '', @PinClick);
  MiHidePhoto := AddMI(PmPhoto, 'Hide', 'hide', '', @MHideClick);
  AddMI(PmPhoto, '-', '', '', nil);
  AddMI(PmPhoto, 'Copy Edits', '', '', @MCopyEditsClick);
  MiPastePhoto := AddMI(PmPhoto, 'Paste Edits', '', '', @MPasteEditsClick);
  AddMI(PmPhoto, 'Undo All Edits', 'undoall', '', @MUndoAllClick);
  AddMI(PmPhoto, '-', '', '', nil);
  AddMI(PmPhoto, 'Export…', 'export', '', @MExportClick);
  AddMI(PmPhoto, 'Merge to HDR…', 'hdrmerge', '', @MergeHDRClick);
  AddMI(PmPhoto, 'Copy File Path', '', '', @MCopyPathClick);
  AddMI(PmPhoto, 'Show in File Manager', 'folder', '', @MShowFileClick);
  AddMI(PmPhoto, 'Delete from Disk…', 'trash', 'Del', @MDeleteClick);
  AddMI(PmPhoto, '-', '', '', nil);
  AddMI(PmPhoto, 'Select All in Folder', 'library', 'Ctrl+A', @MSelectAllClick);
  AddMI(PmPhoto, 'Properties', 'info', '', @MPropsClick);
  MiAISep := AddMI(PmPhoto, '-', '', '', nil);
  MiFaces := AddMI(PmPhoto, 'Find Faces', 'people', '', @MFacesClick);
  MiDescribe := AddMI(PmPhoto, 'Describe Scene', 'search', '', @MDescribeClick);
  MiAIStop := AddMI(PmPhoto, 'Stop Finding Faces / Describing', 'cancel',
    '', @MAIStopClick);

  { the photo view }
  PmView := TPopupMenu.Create(Self);
  AddMI(PmView, 'Back to Library', 'library', 'Esc', @BackClick);
  MiZoom := AddMI(PmView, 'Actual Pixels (1:1)', 'zoom100', '1', @MZoomClick);
  AddMI(PmView, '-', '', '', nil);
  AddMI(PmView, 'Star / Unstar', 'star', 'Ctrl+8', @MStarClick);
  AddMI(PmView, 'Rotate Clockwise', 'rotright', 'Ctrl+]', @MRotRClick);
  AddMI(PmView, 'Rotate Counter-clockwise', 'rotleft', 'Ctrl+[', @MRotLClick);
  AddMI(PmView, 'Add Tag…', 'tag', 'Ctrl+T', @TTagClick);
  AddMI(PmView, 'Hold in Tray', 'pin', '', @PinClick);
  MiHideView := AddMI(PmView, 'Hide', 'hide', '', @MHideClick);
  AddMI(PmView, '-', '', '', nil);
  AddMI(PmView, 'Copy Edits', '', '', @MCopyEditsClick);
  MiPasteView := AddMI(PmView, 'Paste Edits', '', '', @MPasteEditsClick);
  AddMI(PmView, 'Undo All Edits', 'undoall', '', @MUndoAllClick);
  AddMI(PmView, '-', '', '', nil);
  AddMI(PmView, 'Export…', 'export', '', @MExportClick);
  AddMI(PmView, 'Open with Default Application', '', '', @MDefaultAppClick);
  AddMI(PmView, 'Show in File Manager', 'folder', '', @MShowFileClick);
  AddMI(PmView, 'Copy File Path', '', '', @MCopyPathClick);
  AddMI(PmView, 'Delete from Disk…', 'trash', 'Del', @MDeleteClick);
  AddMI(PmView, '-', '', '', nil);
  AddMI(PmView, 'Properties', 'info', '', @MPropsClick);
  MiVAISep := AddMI(PmView, '-', '', '', nil);
  MiVFaces := AddMI(PmView, 'Find Faces', 'people', '', @MFacesClick);
  MiVDescribe := AddMI(PmView, 'Describe Scene', 'search', '', @MDescribeClick);
  MiVAIStop := AddMI(PmView, 'Stop Finding Faces / Describing', 'cancel',
    '', @MAIStopClick);

  { an album: in the folder list or a folder header in the grid }
  PmPeople := TPopupMenu.Create(Self);
  MiPeopleName := AddMI(PmPeople, 'Name This Person…', 'tag', '', @PeopleNameClick);
  MiPeopleForget := AddMI(PmPeople, 'Forget This Name', 'cancel', '',
    @PeopleForgetClick);
  MiPeopleRemove := AddMI(PmPeople, 'Remove These Faces (not a person)…',
    'remove', '', @PeopleRemoveClick);
  MiPeopleSep := AddMI(PmPeople, '-', '', '', nil);
  AddMI(PmPeople, 'Forget All Faces…', 'trash', '', @PeopleForgetAllClick);
  PmFolder := TPopupMenu.Create(Self);
  MiFSelect := AddMI(PmFolder, 'Select All Photos', 'library', '', @MFSelectClick);
  MiFHold := AddMI(PmFolder, 'Hold All in Tray', 'pin', '', @MFHoldClick);
  MiFExport := AddMI(PmFolder, 'Export Album…', 'export', '', @MFExportClick);
  AddMI(PmFolder, '-', '', '', nil);
  MiFDesc := AddMI(PmFolder, 'Edit Description…', 'tag', '', @MFDescClick);
  MiFShow := AddMI(PmFolder, 'Show in File Manager', 'folder', '', @MFShowClick);
  MiFCopy := AddMI(PmFolder, 'Copy Folder Path', '', '', @MFCopyClick);
  MiFRescan := AddMI(PmFolder, 'Rescan Folder', 'search', '', @MFRescanClick);
  AddMI(PmFolder, '-', '', '', nil);
  AddMI(PmFolder, 'Expand All Years', 'calendar', '', @MFExpandClick);
  AddMI(PmFolder, 'Collapse All Years', 'calendar', '', @MFCollapseClick);
  MiFAISep := AddMI(PmFolder, '-', '', '', nil);
  MiFFaces := AddMI(PmFolder, 'Find Faces in Album', 'people', '', @MFFacesClick);
  MiFDescribe := AddMI(PmFolder, 'Describe Album', 'search', '', @MFDescribeClick);
  MiFFacesAll := AddMI(PmFolder, 'Find Faces in All Photos', 'people',
    '', @MFFacesAllClick);
  MiFDescribeAll := AddMI(PmFolder, 'Describe All Photos', 'search',
    '', @MFDescribeAllClick);
  MiFAIStop := AddMI(PmFolder, 'Stop Finding Faces / Describing',
    'cancel', '', @MAIStopClick);
end;

{ what a photo menu acts on: the selection, or the photo being edited }
procedure TMainForm.TargetPhotos(L: TList);
begin
  L.Clear;
  if FEditMode then
  begin
    if Cur <> nil then
      L.Add(Cur);
  end
  else
    Grid.SelectionList(L);
end;

procedure TMainForm.StarList(L: TList);
var
  i: Integer;
  All: Boolean;
begin
  All := L.Count > 0;
  for i := 0 to L.Count - 1 do
  begin
    TPzPhoto(L[i]).Folder.EnsureIni;
    All := All and TPzPhoto(L[i]).Star;
  end;
  { like Picasa: star them all, or unstar if every one is starred }
  for i := 0 to L.Count - 1 do
    if TPzPhoto(L[i]).Star = All then
      ToggleStar(TPzPhoto(L[i]));
  Tray.Invalidate;
  if PnlRight.Visible then
    UpdateProps;
end;

procedure TMainForm.RotateList(L: TList; Delta: Integer);
var
  i: Integer;
begin
  for i := 0 to L.Count - 1 do
    RotatePhoto(TPzPhoto(L[i]), Delta);
  if PnlRight.Visible then
    UpdateProps;
end;

procedure TMainForm.GridContextPopup(Sender: TObject; MousePos: TPoint;
  var Handled: Boolean);
var
  P: TPzPhoto;
begin
  Handled := True;
  P := Grid.HitTest(MousePos.X, MousePos.Y);
  if P <> nil then
  begin
    if not P.Selected then
      Grid.Select(P); // right-click on another photo selects it, as in Picasa
    MiPastePhoto.Enabled := FEditsClip <> '';
    SetHideCaption(MiHidePhoto);
    AIMenuState;
    PmPhoto.PopUp;
    Exit;
  end;
  FMenuFolder := Grid.HitFolder(MousePos.X, MousePos.Y);
  if FMenuFolder <> nil then
    PopupFolderMenu;
end;

procedure TMainForm.ViewerContextPopup(Sender: TObject; MousePos: TPoint;
  var Handled: Boolean);
begin
  Handled := True;
  if Cur = nil then
    Exit;
  if Viewer.Zoom100 then
    MiZoom.Caption := 'Fit to Window'
  else
    MiZoom.Caption := 'Actual Pixels (1:1)';
  MiPasteView.Enabled := FEditsClip <> '';
  SetHideCaption(MiHideView);
  AIMenuState;
  PmView.PopUp;
end;

procedure TMainForm.TreeContextPopup(Sender: TObject; MousePos: TPoint;
  var Handled: Boolean);
var
  N: TTreeNode;
begin
  Handled := True;
  N := Tree.GetNodeAt(MousePos.X, MousePos.Y);
  if (N <> nil) and (N.Data <> nil) and (TObject(N.Data) is TPzPeopleItem) then
  begin
    FMenuPeople := TPzPeopleItem(N.Data);
    if FMenuPeople.Kind = pkGroup then
      MiPeopleName.Caption := 'Name This Person…'
    else
      MiPeopleName.Caption := 'Rename…';
    MiPeopleName.Visible := True;
    MiPeopleForget.Visible := FMenuPeople.Kind = pkPerson;
    MiPeopleRemove.Visible := True;
    MiPeopleSep.Visible := True;
    PmPeople.PopUp;
    Exit;
  end;
  { People itself: only forgetting them all }
  if (N <> nil) and (N = FPeopleNode) and (FaceIdx <> nil) then
  begin
    FMenuPeople := nil;
    MiPeopleName.Visible := False;
    MiPeopleForget.Visible := False;
    MiPeopleRemove.Visible := False;
    MiPeopleSep.Visible := False;
    PmPeople.PopUp;
    Exit;
  end;
  if (N <> nil) and (N.Data <> nil) and (TObject(N.Data) is TPzFolder) then
    FMenuFolder := TPzFolder(N.Data)
  else
    FMenuFolder := nil;
  PopupFolderMenu;
end;

procedure TMainForm.PopupFolderMenu;
var
  Ok: Boolean;
begin
  { a year or empty space: only the expand/collapse items apply }
  Ok := FMenuFolder <> nil;
  MiFSelect.Enabled := Ok;
  MiFHold.Enabled := Ok;
  MiFExport.Enabled := Ok;
  MiFDesc.Enabled := Ok;
  MiFShow.Enabled := Ok;
  MiFCopy.Enabled := Ok;
  MiFRescan.Enabled := Ok;
  AIMenuState;
  MiFFaces.Enabled := Ok;
  MiFDescribe.Enabled := Ok;
  PmFolder.PopUp;
end;

procedure TMainForm.MOpenClick(Sender: TObject);
begin
  if Grid.Selected <> nil then
    GridOpen(Grid, Grid.Selected);
end;

procedure TMainForm.MDefaultAppClick(Sender: TObject);
var
  L: TList;
  i: Integer;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    for i := 0 to Min(L.Count, 10) - 1 do // a handful, not a thousand windows
      OpenDocument(TPzPhoto(L[i]).Path);
  finally
    L.Free;
  end;
end;

function AllHidden(L: TList): Boolean;
var
  i: Integer;
begin
  Result := L.Count > 0;
  for i := 0 to L.Count - 1 do
  begin
    TPzPhoto(L[i]).Folder.EnsureIni;
    Result := Result and TPzPhoto(L[i]).Hidden;
  end;
end;

procedure TMainForm.SetHideCaption(Mi: TMenuItem);
var
  L: TList;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    if AllHidden(L) then
      Mi.Caption := 'Unhide'
    else
      Mi.Caption := 'Hide';
  finally
    L.Free;
  end;
end;

{ like Picasa's Hide/Unhide: hidden=yes in .picasa.ini; hidden photos leave
  the library unless 'Hidden' is down }
procedure TMainForm.MHideClick(Sender: TObject);
var
  L: TList;
  i: Integer;
  ToHide: Boolean;
  N: TPzPhoto;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    if L.Count = 0 then
      Exit;
    ToHide := not AllHidden(L);
    { the editor moves on when its photo disappears from the library }
    N := nil;
    if FEditMode and ToHide and not Grid.ShowHidden then
    begin
      N := Grid.NextPhoto(Cur, 1);
      if N = nil then
        N := Grid.NextPhoto(Cur, -1);
    end;
    for i := 0 to L.Count - 1 do
    begin
      Lib.SetHidden(TPzPhoto(L[i]), ToHide);
      EditsChanged(TPzPhoto(L[i]));
      if ToHide and not Grid.ShowHidden then
        Grid.Forget(TPzPhoto(L[i]));
    end;
    Grid.Relayout;
    Strip.Invalidate;
    Tray.Invalidate;
    if N <> nil then
      ShowPhoto(N)
    else
      SelectionChanged;
  finally
    L.Free;
  end;
end;

procedure TMainForm.MDeleteClick(Sender: TObject);
var
  L: TList;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    DeletePhotos(L);
  finally
    L.Free;
  end;
end;

{ Picasa's 'Delete from Disk': the files go to the desktop trash, from where
  they can be restored (their .picasa.ini entries are kept for that) }
procedure TMainForm.DeletePhotos(L: TList);
var
  i, k: Integer;
  P, N: TPzPhoto;
  Msg, Err, FirstErr: string;
  Gone, Failed: TList;
begin
  if L.Count = 0 then
    Exit;
  if PzIniReadOnly then
  begin
    MessageDlg('Delete from Disk', 'Pizzicato is running read-only (--readonly); ' +
      'nothing is deleted.', mtInformation, [mbOK], 0);
    Exit;
  end;
  if L.Count = 1 then
    Msg := Format('Move "%s" to the trash?', [TPzPhoto(L[0]).Name])
  else
    Msg := Format('Move these %d photos to the trash?', [L.Count]);
  if MessageDlg('Delete from Disk', Msg + LineEnding + LineEnding +
    'The files are removed from their folders; they can be restored ' +
    'from the trash.', mtWarning, [mbYes, mbCancel], 0) <> mrYes then
    Exit;
  { where to go afterwards: the next photo that survives }
  if FEditMode then
    N := Cur
  else
    N := Grid.Selected;
  if (N <> nil) and (L.IndexOf(N) < 0) then
    N := nil;
  if N <> nil then
  begin
    P := N;
    repeat
      N := Grid.NextPhoto(N, 1);
    until (N = nil) or (L.IndexOf(N) < 0);
    if N = nil then
    begin
      N := P;
      repeat
        N := Grid.NextPhoto(N, -1);
      until (N = nil) or (L.IndexOf(N) < 0);
    end;
  end;
  Gone := TList.Create;
  Failed := TList.Create;
  try
    FirstErr := '';
    Screen.Cursor := crHourGlass;
    try
      for i := 0 to L.Count - 1 do
      begin
        P := TPzPhoto(L[i]);
        if PzTrashFile(P.Path, Err) then
          Gone.Add(P)
        else
        begin
          Failed.Add(P);
          if FirstErr = '' then
            FirstErr := Err;
        end;
      end;
    finally
      Screen.Cursor := crDefault;
    end;
    if (Failed.Count > 0) and (MessageDlg('Delete from Disk',
      Format('%d of %d files could not be moved to the trash:',
      [Failed.Count, L.Count]) + LineEnding + FirstErr + LineEnding +
      LineEnding + 'Delete them permanently? This cannot be undone.',
      mtError, [mbYes, mbNo], 0, mbNo) = mrYes) then
      for i := 0 to Failed.Count - 1 do
        if DeleteFile(TPzPhoto(Failed[i]).Path) then
          Gone.Add(Failed[i]);
    for i := 0 to Gone.Count - 1 do
    begin
      P := TPzPhoto(Gone[i]);
      if P.Held then
      begin
        P.Held := False;
        Held.Remove(P);
      end;
      for k := Cache.Count - 1 downto 0 do
        if TViewEntry(Cache[k]).Photo = P then
        begin
          TViewEntry(Cache[k]).Free;
          Cache.Delete(k);
        end;
      Grid.Forget(P);
      Lib.RemovePhoto(P);
    end;
    if Gone.Count = 0 then
      Exit;
    FTreeDirty := True;
    Grid.Relayout;
    Strip.Invalidate;
    if FEditMode and (Gone.IndexOf(Cur) >= 0) then
    begin
      if N <> nil then
        ShowPhoto(N)
      else
      begin
        Cur := nil;
        SetEditMode(False);
      end;
    end
    else if not FEditMode and (N <> nil) then
      Grid.Select(N);
    SelectionChanged;
    UpdateStatus;
  finally
    Gone.Free;
    Failed.Free;
  end;
end;

procedure TMainForm.MStarClick(Sender: TObject);
var
  L: TList;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    StarList(L);
  finally
    L.Free;
  end;
end;

procedure TMainForm.MRotRClick(Sender: TObject);
var
  L: TList;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    RotateList(L, 1);
  finally
    L.Free;
  end;
end;

procedure TMainForm.MRotLClick(Sender: TObject);
var
  L: TList;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    RotateList(L, -1);
  finally
    L.Free;
  end;
end;

procedure TMainForm.MCopyEditsClick(Sender: TObject);
var
  L: TList;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    if L.Count = 0 then
      Exit;
    TPzPhoto(L[0]).Folder.EnsureIni;
    FEditsClip := TPzPhoto(L[0]).Filters;
    if FEditsClip = '' then
      Status.SimpleText := 'This photo has no edits to copy'
    else
      Status.SimpleText := 'Edits copied: ' + FEditsClip;
  finally
    L.Free;
  end;
end;

procedure TMainForm.MPasteEditsClick(Sender: TObject);
var
  L: TList;
  i: Integer;
  P: TPzPhoto;
begin
  if FEditsClip = '' then
    Exit;
  L := TList.Create;
  try
    TargetPhotos(L);
    for i := 0 to L.Count - 1 do
    begin
      P := TPzPhoto(L[i]);
      P.Folder.EnsureIni;
      { Picasa's "paste all effects": the copied chain replaces the photo's;
        the old one goes on the redo stack so it can be brought back }
      if P.Filters <> '' then
        P.Redo := P.Filters + P.Redo;
      P.Filters := FEditsClip;
      EditsChanged(P);
    end;
  finally
    L.Free;
  end;
  if FEditMode then
    LoadSlidersFromChain;
end;

procedure TMainForm.MUndoAllClick(Sender: TObject);
var
  L: TList;
  i: Integer;
  P: TPzPhoto;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    for i := 0 to L.Count - 1 do
    begin
      P := TPzPhoto(L[i]);
      P.Folder.EnsureIni;
      if P.Filters = '' then
        Continue;
      P.Redo := P.Filters + P.Redo;
      P.Filters := '';
      EditsChanged(P);
    end;
  finally
    L.Free;
  end;
  if FEditMode then
    LoadSlidersFromChain;
end;

procedure TMainForm.MExportClick(Sender: TObject);
var
  L: TList;
  Dir: string;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    if (L.Count > 0) and SelectDirectory('Export to folder',
      GetEnvironmentVariable('HOME'), Dir) then
      ExportPhotos(L, Dir);
  finally
    L.Free;
  end;
end;

procedure TMainForm.MCopyPathClick(Sender: TObject);
var
  L: TList;
  i: Integer;
  S: string;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    S := '';
    for i := 0 to L.Count - 1 do
      S := S + IfThen(S = '', '', LineEnding) + TPzPhoto(L[i]).Path;
    if S <> '' then
      Clipboard.AsText := S;
  finally
    L.Free;
  end;
end;

procedure TMainForm.MShowFileClick(Sender: TObject);
var
  L: TList;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    if L.Count > 0 then
      OpenDocument(TPzPhoto(L[0]).Folder.Path);
  finally
    L.Free;
  end;
end;

procedure TMainForm.MSelectAllClick(Sender: TObject);
begin
  if Grid.Selected <> nil then
    Grid.SelectAllInFolder(Grid.Selected.Folder);
end;

procedure TMainForm.MPropsClick(Sender: TObject);
begin
  PnlRight.Visible := True;
  RightPages.ActivePage := TabProps;
  SyncPanelButtons;
  SelectionChanged;
end;

procedure TMainForm.MZoomClick(Sender: TObject);
begin
  ZoomClick(nil);
end;

procedure TMainForm.MFSelectClick(Sender: TObject);
begin
  if FMenuFolder = nil then
    Exit;
  if FEditMode then
    SetEditMode(False);
  FMenuFolder.EnsureIni;
  if FMenuFolder.Count > 0 then
  begin
    Grid.Select(FMenuFolder.Photo(0));
    Grid.SelectAllInFolder(FMenuFolder);
    Grid.ScrollToFolder(FMenuFolder);
  end;
end;

procedure TMainForm.MFHoldClick(Sender: TObject);
var
  k: Integer;
  P: TPzPhoto;
begin
  if FMenuFolder = nil then
    Exit;
  for k := 0 to FMenuFolder.Count - 1 do
  begin
    P := FMenuFolder.Photo(k);
    if Grid.IsShown(P) and not P.Held then
    begin
      P.Held := True;
      Held.Add(P);
    end;
  end;
  SelectionChanged;
end;

procedure TMainForm.MFExportClick(Sender: TObject);
var
  L: TList;
  k: Integer;
  Dir: string;
begin
  if FMenuFolder = nil then
    Exit;
  if not SelectDirectory('Export album "' + FMenuFolder.Name +
    '" to folder', GetEnvironmentVariable('HOME'), Dir) then
    Exit;
  L := TList.Create;
  try
    for k := 0 to FMenuFolder.Count - 1 do
      if Grid.IsShown(FMenuFolder.Photo(k)) then
        L.Add(FMenuFolder.Photo(k));
    if L.Count > 0 then
      ExportPhotos(L, Dir);
  finally
    L.Free;
  end;
end;

procedure TMainForm.MFDescClick(Sender: TObject);
var
  S: string;
begin
  if FMenuFolder = nil then
    Exit;
  FMenuFolder.EnsureIni;
  S := FMenuFolder.Description;
  if not InputQuery('Album description', 'Description of "' +
    FMenuFolder.Name + '":', S) then
    Exit;
  FMenuFolder.SetDescription(Trim(S));
  if FDirtyFolders.IndexOf(FMenuFolder) < 0 then
    FDirtyFolders.Add(FMenuFolder);
  TmrIni.Enabled := False;
  TmrIni.Enabled := True;
  Grid.Invalidate;
end;

procedure TMainForm.MFShowClick(Sender: TObject);
begin
  if FMenuFolder <> nil then
    OpenDocument(FMenuFolder.Path);
end;

procedure TMainForm.MFCopyClick(Sender: TObject);
begin
  if FMenuFolder <> nil then
    Clipboard.AsText := FMenuFolder.Path;
end;

procedure TMainForm.MFRescanClick(Sender: TObject);
begin
  if FMenuFolder = nil then
    Exit;
  { forget the folder's time stamp so the scanner reads it again }
  FMenuFolder.DirMTime := 0;
  Lib.StartScan;
  Status.SimpleText := 'Rescanning ' + FMenuFolder.Path + ' …';
end;

procedure TMainForm.MFExpandClick(Sender: TObject);
begin
  Tree.FullExpand;
end;

procedure TMainForm.MFCollapseClick(Sender: TObject);
begin
  Tree.FullCollapse;
end;

{ the manual face/scene items show only when that indexer is manual
  (--autoface off, --autoscene off) and its model is installed }
procedure TMainForm.AIMenuState;
var
  F, C, Busy: Boolean;
begin
  F := (FaceIdx <> nil) and not FaceIdx.Auto;
  C := (CapIdx <> nil) and not CapIdx.Auto;
  Busy := (F and (FaceIdx.JobDone < FaceIdx.JobTotal)) or
    (C and (CapIdx.JobDone < CapIdx.JobTotal));
  MiFaces.Visible := F;
  MiVFaces.Visible := F;
  MiFFaces.Visible := F;
  MiFFacesAll.Visible := F;
  MiDescribe.Visible := C;
  MiVDescribe.Visible := C;
  MiFDescribe.Visible := C;
  MiFDescribeAll.Visible := C;
  MiFAISep.Visible := F or C;
  MiAISep.Visible := F or C;
  MiVAISep.Visible := F or C;
  MiAIStop.Visible := Busy;
  MiVAIStop.Visible := Busy;
  MiFAIStop.Visible := Busy;
end;

procedure TMainForm.RequestAI(L: TList; Faces: Boolean);
var
  i: Integer;
begin
  for i := 0 to L.Count - 1 do
    if Faces and (FaceIdx <> nil) then
      FaceIdx.Request(TPzPhoto(L[i]).Id)
    else if not Faces and (CapIdx <> nil) then
      CapIdx.Request(TPzPhoto(L[i]).Id);
end;

procedure TMainForm.MFacesClick(Sender: TObject);
var
  L: TList;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    RequestAI(L, True);
  finally
    L.Free;
  end;
end;

procedure TMainForm.MDescribeClick(Sender: TObject);
var
  L: TList;
begin
  L := TList.Create;
  try
    TargetPhotos(L);
    RequestAI(L, False);
  finally
    L.Free;
  end;
end;

procedure TMainForm.MFFacesClick(Sender: TObject);
var
  L: TList;
  k: Integer;
begin
  if FMenuFolder = nil then
    Exit;
  L := TList.Create;
  try
    for k := 0 to FMenuFolder.Count - 1 do
      L.Add(FMenuFolder.Photo(k));
    RequestAI(L, Sender = MiFFaces);
  finally
    L.Free;
  end;
end;

procedure TMainForm.MFDescribeClick(Sender: TObject);
begin
  MFFacesClick(Sender);
end;

procedure TMainForm.MFFacesAllClick(Sender: TObject);
begin
  if FaceIdx <> nil then
    FaceIdx.RequestAll;
end;

procedure TMainForm.MFDescribeAllClick(Sender: TObject);
begin
  if CapIdx <> nil then
    CapIdx.RequestAll;
end;

procedure TMainForm.MAIStopClick(Sender: TObject);
begin
  if FaceIdx <> nil then
    FaceIdx.Cancel;
  if CapIdx <> nil then
    CapIdx.Cancel;
end;

{$I pzbench.inc}


end.
