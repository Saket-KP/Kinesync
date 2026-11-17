@echo off
rem KineSync portal: double-click this file, then use the browser tab it opens.
rem Leave this window open while you use the portal. Close it (or press Ctrl+C) to stop.

setlocal
set "FINAL=%~dp0"

rem Data (features, shots, lyrics, caches) lives inside this folder, in Stage 2\Kinesync.
set "KINESYNC_ROOT=%FINAL%Stage 2\Kinesync"
set "PYTHONIOENCODING=utf-8"

rem Python environment with CUDA PyTorch, diffusers and Whisper. Use .venv inside this folder if one
rem exists, otherwise the original project's .venv two folders up (kinesync_data_v2\.venv).
pushd "%FINAL%..\.."
set "UP=%CD%"
popd
set "PY=%FINAL%.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%UP%\.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo Python environment not found: %PY%
    pause
    exit /b 1
)
if not exist "%FINAL%runs\stage1_w30\best.pt" (
    echo WARNING: no Stage 1 checkpoint at %FINAL%runs\stage1_w30\best.pt
    echo          shot timing will come from the MOCK Stage 1.
    echo.
)

cd /d "%FINAL%Stage 2\Kinesync"

rem open the browser once the server has had a few seconds to start
start "" /min cmd /c "timeout /t 6 /nobreak >nul & start http://127.0.0.1:7860"

echo Starting the KineSync portal at http://127.0.0.1:7860
echo Data:    %KINESYNC_ROOT%
echo Python:  %PY%
echo Stage 1: %FINAL%runs\stage1_w30\best.pt
echo.
"%PY%" -m kinesync.portal.app

echo.
echo The portal has stopped.
pause
