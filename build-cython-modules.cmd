@echo off
set "PYTHON=.\.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
	echo Missing Python interpreter: %PYTHON%
	exit /b 1
)

"%PYTHON%" -c "import Cython" >nul 2>&1
if errorlevel 1 (
	echo Cython is not installed in .venv.
	echo Run .\install.cmd or install the dev dependencies first.
	exit /b 1
)

call "%PYTHON%" build-ext.py %*