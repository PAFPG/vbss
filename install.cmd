@echo off
setlocal
set "project_root=%~dp0"
set "venv_dir=%project_root%.venv"
set "venv_python=%venv_dir%\Scripts\python.exe"

if not exist "%venv_python%" (
	py -3 -m venv "%venv_dir%"
	if errorlevel 1 exit /b 1
) else (
	py -3 -m venv --clear "%venv_dir%"
	if errorlevel 1 exit /b 1
)

"%venv_python%" -m pip install --force-reinstall --no-cache-dir -e "%project_root%."
if errorlevel 1 exit /b 1

endlocal