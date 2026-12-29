; Inno Setup 6 Script для создания установщика Windows (ProjectDesignApp_Setup.exe)
; Перед компиляцией выполните build_windows.bat, чтобы создать dist\ProjectDesignApp\ProjectDesignApp.exe

#define MyAppName "ProjectDesign Studio"
#define MyAppVersion "2.2.0"
#define MyAppPublisher "Treon96 (echaki2216@gmail.com)"
#define MyAppURL "https://github.com/Treon96/ProjectDesign-Studio"
#define MyAppExeName "ProjectDesignApp.exe"

[Setup]
AppId={{7B6F5C93-4D2E-4C19-9A21-38D6E7D10B42}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}/releases
VersionInfoCompany=Treon96
VersionInfoCopyright=Copyright (c) 2026 Treon96 <echaki2216@gmail.com>
VersionInfoProductName=ProjectDesign Studio
VersionInfoProductVersion=2.2.0
VersionInfoDescription=ProjectDesign Studio Installer
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
OutputDir=dist_installer
OutputBaseFilename=ProjectDesignApp_Setup
SetupIconFile=app_icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык на Рабочем столе"; GroupDescription: "Дополнительно:"

[Files]
Source: "dist\ProjectDesignApp\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{#MyAppName} (Wi-Fi для Android)"; Filename: "{app}\{#MyAppExeName}"; Parameters: "--lan"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Запустить {#MyAppName}"; Flags: nowait postinstall skipifsilent
