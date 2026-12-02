@echo off
setlocal

rem Generate baseline scores into data\baselines.csv.
rem Paths are resolved from this file, so it works from any folder.
rem Extra arguments are forwarded, e.g.:
rem   commands\generate_baselines.bat --epochs 10 --models tiny_cnn

cd /d "%~dp0.."

python generate_baselines.py --output data\baselines.csv %*
if errorlevel 1 (
    echo.
    echo Baseline generation failed.
    exit /b 1
)
