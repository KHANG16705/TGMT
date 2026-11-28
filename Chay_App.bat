@echo off
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0src\main.py"
) else (
    echo Khong tim thay moi truong Python .venv. Vui long xem README.md de cai dat.
    pause
)
