@echo off
cd /d "%~dp0"
title DULSIZE AI

set "PY=python"
where py >nul 2>nul && set "PY=py -3"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul
if errorlevel 1 (
    echo Python 3.11 atau lebih baru belum terpasang.
    echo Unduh di https://www.python.org/downloads/ lalu centang "Add python.exe to PATH".
    pause
    exit /b 1
)

if not exist ".venv\siap.txt" (
    echo Menyiapkan aplikasi untuk pertama kali, butuh internet. Mohon tunggu...
    %PY% -m venv .venv || goto gagal
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto gagal
    echo ok> ".venv\siap.txt"
)

echo Website akan terbuka otomatis. Jangan tutup jendela ini selama dipakai.
start "" /b ".venv\Scripts\python.exe" buka_browser.py
".venv\Scripts\python.exe" app.py

:gagal
echo.
echo Aplikasi berhenti. Lihat pesan error di atas.
pause
