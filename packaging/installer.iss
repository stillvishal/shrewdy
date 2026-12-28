; Inno Setup script for the per-user Shrewdy Windows installer.
; Build the PyInstaller bundle first (scripts\build-windows.bat), then run:
;     iscc packaging\installer.iss
; to produce dist\ShrewdySetup.exe.
;
; --- Branding knobs: rename the app/installer by editing these lines ---
; Keep MyAppName/MyAppExeName in sync with APP_NAME in Shrewdy.spec and
; scripts\build-windows.bat.
#define MyAppName "Shrewdy"
#define MyAppVersion "0.1.0"
#define MyAppPublisher "Shrewdy"
#define OutputBaseFilename "ShrewdySetup"
#define MyAppExeName "Shrewdy.exe"

[Setup]
AppId={{7B7C5D7A-4E7B-4A8F-9D64-6D2A7C7C1A21}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename={#OutputBaseFilename}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\{#MyAppExeName}
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\{#MyAppName}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{userdesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}"
