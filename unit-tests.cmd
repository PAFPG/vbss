@echo off
rem Run the vbsdecode unit-test suite.
rem Usage: unit-tests.cmd [pytest-options]
rem   e.g. unit-tests.cmd -v              - verbose
rem        unit-tests.cmd -k block        - only block tests
rem        unit-tests.cmd -m integration  - only integration tests
rem        unit-tests.cmd -m "not integration" - skip integration tests

setlocal
cd /d "%~dp0"

set PYTHONPATH=src
set TEST_TEMP_ROOT=%TEMP%\vbs-pytest
if not exist "%TEST_TEMP_ROOT%" mkdir "%TEST_TEMP_ROOT%"
set PYTEST_DEBUG_TEMPROOT=%TEST_TEMP_ROOT%\debug-%RANDOM%-%RANDOM%
if not exist "%PYTEST_DEBUG_TEMPROOT%" mkdir "%PYTEST_DEBUG_TEMPROOT%"
set PYTEST_BASETEMP=%TEST_TEMP_ROOT%\run-%RANDOM%-%RANDOM%
.venv\Scripts\python.exe -m pytest -p no:cacheprovider unit-tests -v --tb=short --basetemp "%PYTEST_BASETEMP%" %*
