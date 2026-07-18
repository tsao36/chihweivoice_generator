@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "ROOT_DIR=%SCRIPT_DIR%.."
set "PYTHON_EXE=%ROOT_DIR%\.venv\Scripts\python.exe"
set "APP_SCRIPT=%SCRIPT_DIR%run_bluemagpie_backend.py"

if "%HOST%"=="" set "HOST=127.0.0.1"
if "%PORT%"=="" set "PORT=8080"
if "%DEVICE%"=="" set "DEVICE=cpu"
if "%DECODER_CONFIG_NAME%"=="" set "DECODER_CONFIG_NAME=modded_dac_vq"
if "%MAX_TEXT_LENGTH%"=="" set "MAX_TEXT_LENGTH=0"
if "%WORKERS%"=="" set "WORKERS=1"
if "%CHECKPOINT_BASE_DIR%"=="" set "CHECKPOINT_BASE_DIR=%ROOT_DIR%"
if "%LLAMA_CHECKPOINT_PATH%"=="" set "LLAMA_CHECKPOINT_PATH=%CHECKPOINT_BASE_DIR%\checkpoints\fish-speech-1.5"
if "%DECODER_CHECKPOINT_PATH%"=="" set "DECODER_CHECKPOINT_PATH=%CHECKPOINT_BASE_DIR%\checkpoints\fish-speech-1.5\firefly-gan-vq-fsq-8x1024-21hz-generator.pth"

if not exist "%PYTHON_EXE%" (
  echo [ERROR] Python executable not found at:
  echo %PYTHON_EXE%
  pause
  exit /b 1
)

if not exist "%APP_SCRIPT%" (
  echo [ERROR] App script not found at:
  echo %APP_SCRIPT%
  pause
  exit /b 1
)

pushd "%SCRIPT_DIR%"
"%PYTHON_EXE%" "%APP_SCRIPT%" ^
  --host "%HOST%" ^
  --port "%PORT%" ^
  --device "%DEVICE%" ^
  --llama-checkpoint-path "%LLAMA_CHECKPOINT_PATH%" ^
  --decoder-checkpoint-path "%DECODER_CHECKPOINT_PATH%" ^
  --decoder-config-name "%DECODER_CONFIG_NAME%" ^
  --max-text-length "%MAX_TEXT_LENGTH%" ^
  --workers "%WORKERS%"
set "EXIT_CODE=%ERRORLEVEL%"
popd

if not "%EXIT_CODE%"=="0" (
  echo.
  echo Backend exited with code %EXIT_CODE%.
  echo Check that the checkpoint paths exist and that the environment has the required dependencies.
  pause
)

endlocal
exit /b %EXIT_CODE%
