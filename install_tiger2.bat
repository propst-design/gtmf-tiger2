@echo off
cd /d "%~dp0"
if not exist "data\addons\tiger2\desc.addpack" (
    echo [ERROR] Extract gtmf-tiger2 zip directly into your Graviteam Tactics Mius-Front folder first!
    pause
    exit /b 1
)
install_tiger2.exe --install
echo.
echo Launch Graviteam Tactics: Mius-Front from Steam to see the Pz.Kpfw. VI Ausf. B "Tiger II" in Encyclopedia and Quick Battle!
pause
