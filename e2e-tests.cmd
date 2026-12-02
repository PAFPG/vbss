@echo off
rem Run the VBS end-to-end test suite.
rem
rem Usage:
rem   e2e-tests.cmd                   — run all fixtures
rem   e2e-tests.cmd --update-baselines — record current timings as new baselines
rem   e2e-tests.cmd filesystem        — run fixtures whose filename contains "filesystem"
rem
rem Public fixtures: place video files and sidecars in e2e-tests\fixtures\
rem Private fixtures: place them in ignored e2e-tests\fixtures\private\
rem   Name format: <anything>_md5_<32-hex-md5>.<ext>
rem   Example:     fotaq_3_md5_a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4.avi
rem
rem Exit code: 0 = all passed, 1 = failures, 2 = bad arguments

setlocal
cd /d "%~dp0"

set PYTHONPATH=src
.venv\Scripts\python.exe e2e-tests\run-e2e.py %*
exit /b %ERRORLEVEL%
