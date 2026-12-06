; QuantLab v2.5 Windows 10/11 Inno Setup Installer (--onedir LGPL-3.0 compliant)

#ifndef MyAppVersion
  #define MyAppVersion "0.1.0"
#endif

[Setup]
AppId={{8D6D8F3B-3A87-4D62-9F5B-5A0D32F1E4C9}
AppName=QuantLab
AppVersion={#MyAppVersion}
AppPublisher=QuantLab
DefaultDirName={localappdata}\QuantLab
DefaultGroupName=QuantLab
PrivilegesRequired=lowest
OutputDir=dist
OutputBaseFilename=quantlab-setup-{#MyAppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
LicenseFile=..\..\LICENSE

[Files]
Source: "..\..\dist\quantlab-client\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\NOTICE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\QuantLab"; Filename: "{app}\quantlab-client.exe"
Name: "{autodesktop}\QuantLab"; Filename: "{app}\quantlab-client.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Run]
Filename: "{app}\quantlab-client.exe"; Description: "Launch QuantLab"; Flags: nowait postinstall skipifsilent
