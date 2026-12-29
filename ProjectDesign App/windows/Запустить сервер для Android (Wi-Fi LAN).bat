@echo off
chcp 65001 >nul
setlocal
set "PY_EXE=%LocalAppData%\Programs\Python\Python314\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"
echo === Запуск сервера ProjectDesign App с доступом для Android по Wi-Fi ===
"%PY_EXE%" "%~dp0run_desktop.py" --lan
