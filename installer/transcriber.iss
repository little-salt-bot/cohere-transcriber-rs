; Cohere Transcriber installer.
;
; The app links against the MSVC runtime app-local, so the exe needs seven CRT
; DLLs beside it. A zip leaves all of them loose in the user's Downloads folder.
; This script installs the exe and its DLLs into one directory instead.
;
; Build: iscc /DAppVersion=0.9.0 transcriber.iss

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppName=Cohere Transcriber
AppVersion={#AppVersion}
AppPublisher=little-salt-bot
AppPublisherURL=https://github.com/little-salt-bot/cohere-transcriber-rs
DefaultDirName={autopf}\Cohere Transcriber
DefaultGroupName=Cohere Transcriber
; No admin prompt: without elevation {autopf} resolves to the per-user Programs
; folder. A dictation tool must not require an administrator to install.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
; x64 (not x64compatible): valid since Inno Setup 6.0, so the CI toolchain cannot
; break the script by shipping an older compiler.
ArchitecturesInstallIn64BitMode=x64
UninstallDisplayIcon={app}\transcriber.exe
UninstallDisplayName=Cohere Transcriber
OutputBaseFilename=transcriber-setup-{#AppVersion}
OutputDir=Output
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
DisableProgramGroupPage=yes
; A running copy holds the exe open, and the restart would fail.
CloseApplications=yes
RestartApplications=no

[Tasks]
Name: "autostart"; Description: "Start Cohere Transcriber when I sign in"; Flags: checkedonce
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Files]
; The exe and the runtime DLLs it needs. All of them must sit next to the exe:
; app-local deployment does not search subdirectories.
Source: "..\dist-windows\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs

[Icons]
Name: "{group}\Cohere Transcriber"; Filename: "{app}\transcriber.exe"
Name: "{group}\Uninstall Cohere Transcriber"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Cohere Transcriber"; Filename: "{app}\transcriber.exe"; Tasks: desktopicon

[Registry]
; The app is a tray utility, so autostart is a plain Run entry, not a service.
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; \
  ValueType: string; ValueName: "Cohere Transcriber"; \
  ValueData: """{app}\transcriber.exe"""; \
  Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\transcriber.exe"; Description: "Start Cohere Transcriber"; \
  Flags: nowait postinstall skipifsilent

; Settings, the model, and the logs live in %APPDATA% and stay behind on
; purpose: an update reinstalls over the same directory and must not refetch a
; 300 MB model. The uninstaller removes only what this script installed.
