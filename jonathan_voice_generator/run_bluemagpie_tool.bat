@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "PYTHON_EXE=%SCRIPT_DIR%..\.venv312\Scripts\python.exe"
set "APP_SCRIPT=%SCRIPT_DIR%bluemagpie_tts_tool.py"
if "%UI_HOST%"=="" set "UI_HOST=127.0.0.1"
if "%UI_PORT%"=="" set "UI_PORT=7860"
if "%BLUEMAGPIE_SAFE_MODE%"=="" set "BLUEMAGPIE_SAFE_MODE=1"

if "%BLUEMAGPIE_SAFE_MODE%"=="1" (
  rem Default to CPU-only on non-CUDA PCs.
  set "CUDA_VISIBLE_DEVICES=-1"
  if "%OMP_NUM_THREADS%"=="" set "OMP_NUM_THREADS=4"
  if "%MKL_NUM_THREADS%"=="" set "MKL_NUM_THREADS=4"
)

set "NO_PROXY=127.0.0.1,localhost"
set "no_proxy=127.0.0.1,localhost"

if not exist "%PYTHON_EXE%" (
  echo [ERROR] Python executable not found at:
  echo %PYTHON_EXE%
  echo.
  echo Please create the compatible Python 3.12 venv at c:\whisper_ov\.venv312
  pause
  exit /b 1
)

if not exist "%APP_SCRIPT%" (
  echo [ERROR] App script not found at:
  echo %APP_SCRIPT%
  pause
  exit /b 1
)

for /f "usebackq delims=" %%A in (`powershell -NoProfile -Command "$listeners = Get-NetTCPConnection -State Listen -LocalPort %UI_PORT% -ErrorAction SilentlyContinue; if ($listeners) { 'IN_USE' } else { 'FREE' }"`) do set "PORT_STATE=%%A"
if /i "%PORT_STATE%"=="IN_USE" (
  echo [ERROR] Port %UI_PORT% is already in use.
  echo Close the existing app first, then run this file again.
  echo.
  echo To inspect current listener:
  echo   netstat -ano ^| findstr :%UI_PORT%
  pause
  exit /b 1
)

pushd "%SCRIPT_DIR%"
"%PYTHON_EXE%" "%APP_SCRIPT%" --ui-host "%UI_HOST%" --ui-port "%UI_PORT%"
set "EXIT_CODE=%ERRORLEVEL%"
popd

if not "%EXIT_CODE%"=="0" (
  echo.
  echo Program exited with code %EXIT_CODE%.
  pause
)

endlocal
exit /b %EXIT_CODE%
