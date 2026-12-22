@echo off
cd /d "%~dp0"
if exist "install_tiger2.exe" (
    install_tiger2.exe --uninstall
)
if exist "data\addons\tiger2" (
    rmdir /S /Q "data\addons\tiger2"
)
echo Tiger II mod uninstalled cleanly (all DLCs preserved).
pause
