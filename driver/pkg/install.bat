@echo off
setlocal
if not exist "%~dp0fbt\driver.vrdrivermanifest" (
  echo Please extract the whole zip first, then run install.bat again.
  pause & exit /b 1
)
tasklist /fi "imagename eq vrserver.exe" | find /i "vrserver.exe" >nul && (
  echo Please close SteamVR first, then run install.bat again.
  pause & exit /b 1
)
set "NEW=?"
set "OLD="
set /p NEW=<"%~dp0fbt\VERSION"
if exist "%LOCALAPPDATA%\fbt-driver\fbt" set "OLD=1.0.0"
if exist "%LOCALAPPDATA%\fbt-driver\fbt\VERSION" set /p OLD=<"%LOCALAPPDATA%\fbt-driver\fbt\VERSION"
title fbt driver %NEW%
if defined OLD (echo fbt driver: installed %OLD%, this one %NEW%) else (echo fbt driver %NEW%)
set "RT="
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "(Get-Content -Raw -Encoding UTF8 $env:LOCALAPPDATA\openvr\openvrpaths.vrpath | ConvertFrom-Json).runtime[0]"`) do set "RT=%%i"
if not exist "%RT%\bin\win64\vrpathreg.exe" (
  echo SteamVR was not found. Install it and start it once first.
  pause & exit /b 1
)
set "DST=%LOCALAPPDATA%\fbt-driver\fbt"
robocopy "%~dp0fbt" "%DST%" /mir >nul
if errorlevel 8 ( echo Copy failed. & pause & exit /b 1 )
"%RT%\bin\win64\vrpathreg.exe" adddriver "%DST%"
if errorlevel 1 ( echo Registration failed. & pause & exit /b 1 )
echo Installed version %NEW%. Start SteamVR. USB cable and LAN are both supported.
pause
