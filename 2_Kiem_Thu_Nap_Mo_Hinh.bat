@echo off
setlocal
chcp 65001 > nul
cd /d "%~dp0"
set "DA06_PYTHON=py -3.12"
if defined VIRTUAL_ENV (
    python -c "import sys; assert sys.version_info[:2] == (3, 12)" >nul 2>&1 && set "DA06_PYTHON=python"
)
rem Prefer the private environment created by 00_Cai_Dat_Moi_Truong.bat (ASCII path, see that file)
if not defined DA06_VENV set "DA06_VENV=%PUBLIC%\DA06_venv"
if exist "%DA06_VENV%\Scripts\python.exe" set "DA06_PYTHON=%DA06_VENV%\Scripts\python.exe"
%DA06_PYTHON% -c "import sys; assert sys.version_info[:2] == (3, 12)" >nul 2>&1
if errorlevel 1 set "DA06_PYTHON=python"
%DA06_PYTHON% -c "import sys; assert sys.version_info[:2] == (3, 12)" >nul 2>&1
if errorlevel 1 (
    echo Can cai Python 3.12, sau do mo lai file nay.
    if not defined DA06_NO_PAUSE pause
    exit /b 1
)
%DA06_PYTHON% -X utf8 "Code/test_load_model.py"
if errorlevel 1 goto failed
%DA06_PYTHON% -X utf8 "Code/test_app_workbench.py"
if errorlevel 1 goto failed
echo PASS: Ca hai bo kiem thu model va giao dien da hoan thanh.
if not defined DA06_NO_PAUSE pause
exit /b 0
:failed
echo FAIL: Kiem thu chua dat. Xem thong bao ben tren.
echo Neu thieu thu vien, chay: %DA06_PYTHON% -m pip install -r Code/requirements.txt
if not defined DA06_NO_PAUSE pause
exit /b 1
