@echo off
rem Run the project on Windows.
rem   run.bat                          dashboard at http://localhost:8501
rem   run.bat cli --max-seconds 60     command line (options after "cli" go to main.py)
rem   run.bat test                     run the tests
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "VENV=.venv"
set "PY=%VENV%\Scripts\python.exe"
set "STAMP=%VENV%\requirements.installed"

if exist "%PY%" goto install

set "BASE=python"
where py >nul 2>nul && set "BASE=py -3"
%BASE% --version >nul 2>nul
if errorlevel 1 (
    echo Python 3 is not installed. Install it from python.org, tick "Add python.exe to PATH", then try again.
    pause
    exit /b 1
)
echo Creating virtual environment...
%BASE% -m venv "%VENV%"
if errorlevel 1 goto failed

:install
rem Install libraries the first time, and again whenever requirements.txt changes
fc /b requirements.txt "%STAMP%" >nul 2>nul
if not errorlevel 1 goto check_js
echo Installing libraries (may take a few minutes the first time)...
"%PY%" -m pip install --upgrade pip -q
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
copy /y requirements.txt "%STAMP%" >nul

:check_js
where node >nul 2>nul
if not errorlevel 1 goto run
where deno >nul 2>nul
if not errorlevel 1 goto run
echo Note: fetching YouTube videos needs Node.js or Deno. Everything else works without them.

:run
set "MODE=%~1"
if "%MODE%"=="" set "MODE=app"
if /i "%MODE%"=="app" "%PY%" -m streamlit run app.py & goto done
if /i "%MODE%"=="cli" "%PY%" main.py %2 %3 %4 %5 %6 %7 %8 %9 & goto done
if /i "%MODE%"=="test" "%PY%" -m pytest -q & goto done
echo Usage: run.bat [app^|cli^|test] [options]
exit /b 1

:failed
echo Setup failed. Read the error above, fix it, then run run.bat again.

:done
pause
