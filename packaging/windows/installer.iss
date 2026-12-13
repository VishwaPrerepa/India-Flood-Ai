; Inno Setup recipe for the Windows installer of India Flood AI.
;
; It packs the app folder made by PyInstaller (dist\IndiaFloodAI) into one
; installer: dist\IndiaFloodAI-Setup-<version>.exe. It installs for the
; current user only, so no administrator password is needed, and adds
; Start-menu and desktop shortcuts.
;
; Build on Windows (the GitHub workflow does this automatically):
;     ISCC.exe /DMyAppVersion=1.0.0 packaging\windows\installer.iss

#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif
#define MyAppName "India Flood AI"
#define MyAppExe "IndiaFloodAI.exe"

[Setup]
AppId={{4148FEB9-D200-4134-A8F6-99DFA459F3DF}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher=India Flood AI contributors
AppComments=Flood risk for every district in India for the next 7 days
DefaultDirName={localappdata}\Programs\India Flood AI
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\..\dist
OutputBaseFilename=IndiaFloodAI-Setup-{#MyAppVersion}
SetupIconFile=..\icon.ico
UninstallDisplayIcon={app}\{#MyAppExe}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
LicenseFile=..\..\LICENSE

[Tasks]
Name: "desktopicon"; Description: "Put a shortcut on the desktop"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\..\dist\IndiaFloodAI\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExe}"; Description: "Open India Flood AI now"; Flags: nowait postinstall skipifsilent
