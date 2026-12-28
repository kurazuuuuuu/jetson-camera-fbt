@echo off
setlocal
set "RT="
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "(Get-Content -Raw -Encoding UTF8 $env:LOCALAPPDATA\openvr\openvrpaths.vrpath | ConvertFrom-Json).runtime[0]"`) do set "RT=%%i"
"%RT%\bin\win64\vrpathreg.exe" removedriver "%LOCALAPPDATA%\fbt-driver\fbt"
if exist "%LOCALAPPDATA%\fbt-driver\fbt" rmdir /s /q "%LOCALAPPDATA%\fbt-driver\fbt"
echo Removed.
pause
