@echo off
rem One-shot installer for Windows.
rem   setup.bat                 install everything and verify
rem   setup.bat --skip-tests    skip the final self-test
rem   setup.bat --cpu           install CPU-only PyTorch (much smaller download)
rem   setup.bat --recreate      delete .venv and start clean
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "VENV=.venv"
set "PY=%VENV%\Scripts\python.exe"
set "STAMP=%VENV%\requirements.installed"
set "SKIP_TESTS=0"
set "CPU=0"
set "RECREATE=0"
:args
if "%~1"=="" goto args_done
if /i "%~1"=="--skip-tests" set "SKIP_TESTS=1"
if /i "%~1"=="--cpu" set "CPU=1"
if /i "%~1"=="--recreate" set "RECREATE=1"
shift
goto args
:args_done

echo.
echo ==^> Checking Python
set "BASE="
for %%V in (3.12 3.11 3.13 3.10 3.9) do (
    if not defined BASE (
        py -%%V -c "pass" >nul 2>nul && set "BASE=py -%%V"
    )
)
if not defined BASE (
    python -c "import sys; sys.exit(0 if (3,9)<=sys.version_info[:2]<=(3,13) else 1)" >nul 2>nul && set "BASE=python"
)
if not defined BASE (
    echo ERROR: Python 3.9 - 3.13 not found.
    echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH",
    echo or run:  winget install Python.Python.3.12
    goto failed
)
%BASE% --version

echo.
echo ==^> Preparing virtual environment
if "%RECREATE%"=="1" if exist "%VENV%" rmdir /s /q "%VENV%"
if exist "%PY%" (
    "%PY%" -c "pass" >nul 2>nul || rmdir /s /q "%VENV%"
)
if not exist "%PY%" (
    %BASE% -m venv "%VENV%"
    if errorlevel 1 goto failed
)

echo.
echo ==^> Installing libraries (several minutes on first run)
"%PY%" -m pip install --upgrade pip -q
if errorlevel 1 goto failed
if "%CPU%"=="1" (
    "%PY%" -c "import torch" >nul 2>nul
    if errorlevel 1 (
        echo Installing CPU-only PyTorch...
        "%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
        if errorlevel 1 goto failed
    )
)
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
copy /y requirements.txt "%STAMP%" >nul

echo.
echo ==^> Checking model weights
if not exist yolo11n.pt (
    echo Downloading yolo11n.pt...
    "%PY%" -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
    if errorlevel 1 (
        echo ERROR: could not download yolo11n.pt - check your internet connection.
        goto failed
    )
) else (
    echo yolo11n.pt present.
)
if not exist potholes.pt echo Note: potholes.pt not found - the pothole page needs it.

where node >nul 2>nul && goto js_ok
where deno >nul 2>nul && goto js_ok
echo Note: YouTube download needs Node.js or Deno (winget install OpenJS.NodeJS.LTS). Everything else works without it.
:js_ok

if "%SKIP_TESTS%"=="1" goto done
echo.
echo ==^> Running self-test
"%PY%" -m pytest -q
if errorlevel 1 goto failed

:done
echo.
echo ==^> Setup complete
echo Start the dashboard:  run.bat        (opens http://localhost:8501)
echo Command line:         run.bat cli --source video.mp4
pause
exit /b 0

:failed
echo.
echo Setup failed. Read the error above, fix it, then run setup.bat again.
pause
exit /b 1
