@echo off
setlocal
chcp 65001 > nul
cd /d "%~dp0"
echo === DA06 - Cai dat moi truong (chi can chay 1 lan tren moi may) ===
rem The environment lives in an ASCII-only folder: on Windows, threadpoolctl cannot load
rem numpy's DLLs from paths with Vietnamese accents such as "Nam 3 Ky 1" written with diacritics.
if not defined DA06_VENV set "DA06_VENV=%PUBLIC%\DA06_venv"
set "DA06_BASE=py -3.12"
%DA06_BASE% -c "import sys; assert sys.version_info[:2] == (3, 12)" >nul 2>&1
if errorlevel 1 set "DA06_BASE=python"
%DA06_BASE% -c "import sys; assert sys.version_info[:2] == (3, 12)" >nul 2>&1
if errorlevel 1 (
    echo Chua co Python 3.12. Cai tu https://www.python.org/downloads/release/python-31210/
    echo Khi cai nho tick "Add python.exe to PATH", sau do mo lai file nay.
    if not defined DA06_NO_PAUSE pause
    exit /b 1
)
if not exist "%DA06_VENV%\Scripts\python.exe" (
    echo [1/3] Tao moi truong rieng tai %DA06_VENV% ...
    %DA06_BASE% -m venv "%DA06_VENV%"
)
if not exist "%DA06_VENV%\Scripts\python.exe" (
    echo Khong tao duoc moi truong. Chup man hinh loi gui truong nhom.
    if not defined DA06_NO_PAUSE pause
    exit /b 1
)
echo [2/3] Cai thu vien dung phien ban trong Code\requirements.txt (lan dau mat vai phut)...
"%DA06_VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r Code\requirements.txt
if errorlevel 1 (
    echo Cai thu vien that bai. Kiem tra mang Internet roi chay lai file nay.
    if not defined DA06_NO_PAUSE pause
    exit /b 1
)
echo [3/3] Kiem tra nhanh moi truong, du lieu va mo hinh...
"%DA06_VENV%\Scripts\python.exe" -X utf8 Code\check_project.py --output Results\install_check.json
if errorlevel 1 (
    echo Kiem tra chua dat. Xem dong FAIL ben tren va Results\install_check.json
    if not defined DA06_NO_PAUSE pause
    exit /b 1
)
echo.
echo XONG. Mo ung dung bang 3_Khoi_Chay_Web_App.bat. Cac file .bat khac tu dung moi truong nay.
echo Muon go bo: xoa thu muc %DA06_VENV%
if not defined DA06_NO_PAUSE pause
exit /b 0
