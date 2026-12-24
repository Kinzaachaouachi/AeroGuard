@echo off
setlocal
cd /d "%~dp0"
echo [P] Objective 6 isolated preview
echo [T] Full team backend (Python 3.10 and real assets required)
choice /C PT /N /M "Choose P or T: "
if errorlevel 2 (
    py -3.12 -B backend\services\objective6\local_setup.py run --mode team
) else (
    py -3.12 -B backend\services\objective6\local_setup.py run --mode preview
)
echo.
pause
