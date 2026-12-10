@echo off
setlocal

set "APP_DIR=%~dp0qck_maker\"
call "%~dp0python_environment.bat"
if errorlevel 1 exit /b %ERRORLEVEL%

if not exist "%ENV_PYTHON%" (
    echo Intended Conda environment Python was not found:
    echo   %ENV_PYTHON%
    echo.
    echo Update python_environment.bat in the apps directory or define EMORAL_PYTHON.
    pause
    exit /b 1
)

echo Verifying the configured scientific environment...
"%ENV_PYTHON%" "%APP_DIR%.py\verify_quicklook_environment.py"
if errorlevel 1 (
    echo.
    echo Streamlit was not started because environment validation failed.
    pause
    exit /b 1
)

cd /d "%APP_DIR%"
echo.
echo Starting the local quicklook interface with:
echo   %ENV_PYTHON%
"%ENV_PYTHON%" -m streamlit run "%APP_DIR%.py\streamlit_quicklook.py" ^
    --server.address localhost --server.port 8501 --browser.serverAddress localhost
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo Streamlit exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
