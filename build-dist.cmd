@echo off
rem Build PyInstaller distributables for both CLI entry points.
rem Rebuilds the Cython _mfm_accel extension first.
rem Outputs:
rem   dist\vbs\vbss.exe
rem   dist\vbse\vbse.exe

setlocal
cd /d "%~dp0"

set "PYTHON=.\.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo Missing Python interpreter: %PYTHON%
    echo Create the repository virtual environment first.
    exit /b 1
)

echo Installing pinned build tools in .venv...
call "%PYTHON%" -m pip install -r requirements-build.txt
if errorlevel 1 goto :error

echo.
echo Rebuilding Cython extension...
call "%PYTHON%" build-ext.py
if errorlevel 1 goto :error

echo.
echo Building decoder executable...
call "%PYTHON%" -m PyInstaller --noconfirm vbs.spec
if errorlevel 1 goto :error

echo.
echo Building encoder executable...
call "%PYTHON%" -m PyInstaller --noconfirm vbse.spec
if errorlevel 1 goto :error

echo.
echo Build complete.
echo   dist\vbs\vbss.exe
echo   dist\vbse\vbse.exe
exit /b 0

:error
echo.
echo Build failed.
exit /b 1
