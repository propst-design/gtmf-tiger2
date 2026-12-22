@echo off
copy /Y "tiger2_mod\backup\paths.cfgpack.orig" "data\paths.cfgpack"
rmdir /S /Q "data\addons\tiger2"
echo Tiger II mod uninstalled cleanly.
