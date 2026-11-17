@echo off
rem KineSync portal. Double-click this file, then use the browser tab it opens.
rem
rem First run: creates a Python environment in .venv and installs everything (about 3 GB of downloads,
rem 5-15 minutes). The first song then downloads the AI models (about 10 GB, once). Later runs start at once.
rem Leave this window open while you use the portal. Close it (or press Ctrl+C) to stop.
rem
rem   run_portal.bat          set up if needed, then start the portal
rem   run_portal.bat setup    only set up (or repair) the environment
rem
rem To use a Python environment you already have, set KINESYNC_PYTHON to its python.exe first.

setlocal
set "ROOT=%~dp0"
set "VENV=%ROOT%.venv"
set "READY=%VENV%\kinesync_ready.txt"

rem ---------------------------------------------------------------- Python environment
if defined KINESYNC_PYTHON (
    set "PY=%KINESYNC_PYTHON%"
    goto :have_python
)
set "PY=%VENV%\Scripts\python.exe"
if /i "%~1"=="setup" goto :setup
if exist "%READY%" goto :have_python

:setup
echo Setting up the KineSync environment in %VENV%
echo This downloads about 3 GB and takes 5-15 minutes. It happens only once.
echo.

rem a Python between 3.10 and 3.13 (the versions every pinned package supports)
set "BASE="
for %%v in (3.13 3.12 3.11 3.10) do (
    if not defined BASE (
        py -%%v -c "import sys" >nul 2>&1 && set "BASE=py -%%v"
    )
)
if not defined BASE (
    python -c "import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)" >nul 2>&1 && set "BASE=python"
)
if not defined BASE (
    echo No suitable Python found. Install Python 3.13 from https://www.python.org/downloads/
    echo ^(tick "Add python.exe to PATH" in the installer^), then run this file again.
    goto :fail
)
echo Using %BASE%

if not exist "%PY%" (
    %BASE% -m venv "%VENV%" || goto :fail
)
"%PY%" -m pip install --upgrade pip || goto :fail

where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo No NVIDIA GPU found: installing the CPU build of PyTorch.
    "%PY%" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu || goto :fail
) else (
    echo NVIDIA GPU found: installing PyTorch with CUDA 12.8.
    "%PY%" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128 || goto :fail
)
"%PY%" -m pip install -r "%ROOT%requirements.txt" || goto :fail

rem Whisper calls "ffmpeg": put the bundled binary into .venv\Scripts under that name
"%PY%" -c "import imageio_ffmpeg, shutil, sys, os; shutil.copy(imageio_ffmpeg.get_ffmpeg_exe(), os.path.join(sys.prefix, 'Scripts', 'ffmpeg.exe'))" || goto :fail

echo setup finished %DATE% %TIME%> "%READY%"
echo.
echo Setup finished.
echo.
if /i "%~1"=="setup" goto :end

:have_python
if not exist "%PY%" (
    echo Python not found: %PY%
    goto :fail
)

rem ---------------------------------------------------------------- start the portal
set "PATH=%VENV%\Scripts;%PATH%"
set "KINESYNC_ROOT=%ROOT%Stage 2\Kinesync"
set "PYTHONIOENCODING=utf-8"

where nvidia-smi >nul 2>&1
if errorlevel 1 (
    set "KINESYNC_PLACEHOLDER=1"
    echo NOTE: no NVIDIA GPU found. Storyboards will have text placeholders instead of drawn panels;
    echo       shot timing, shot content, the sheet and the cut list are still generated.
    echo.
)

cd /d "%ROOT%Stage 2\Kinesync"

rem open the browser once the server has had a few seconds to start
start "" /min cmd /c "timeout /t 8 /nobreak >nul & start http://127.0.0.1:7860"

echo Starting the KineSync portal at http://127.0.0.1:7860
echo Python:  %PY%
echo.
"%PY%" -m kinesync.portal.app
echo.
echo The portal has stopped.
goto :end

:fail
echo.
echo Setup or start-up failed; see the messages above. Fix the problem and run this file again
echo (run_portal.bat setup repairs the environment).

:end
pause
endlocal
