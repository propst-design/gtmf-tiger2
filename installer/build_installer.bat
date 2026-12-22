@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cl /nologo /std:c++17 /O2 /MT /EHsc /W3 /Fe:install_tiger2.exe install_tiger2.cpp
if errorlevel 1 exit /b 1
del /F /Q install_tiger2.obj 2>nul
echo [OK] Built install_tiger2.exe!
