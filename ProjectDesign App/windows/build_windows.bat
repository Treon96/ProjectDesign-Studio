@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo === ProjectDesign App — Сборка Windows (.exe и установщик) ===

set "PY_EXE="
if exist "%LocalAppData%\Programs\Python\Python314\python.exe" set "PY_EXE=%LocalAppData%\Programs\Python\Python314\python.exe"
if "%PY_EXE%"=="" set "PY_EXE=python"

echo [1/2] Запуск PyInstaller (%PY_EXE%)...
"%PY_EXE%" -m PyInstaller --noconfirm --clean "ProjectDesignApp.spec"
if errorlevel 1 (
    echo Ошибка сборки PyInstaller! Проверьте установленные зависимости.
    pause
    exit /b 1
)

echo [SUCCESS] Сборка .exe завершена: windows\dist\ProjectDesignApp\ProjectDesignApp.exe

set "ISCC_EXE="
if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if exist "%LocalAppData%\Programs\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%LocalAppData%\Programs\Inno Setup 6\ISCC.exe"

if not "%ISCC_EXE%"=="" (
    echo [2/2] Сборка установщика Inno Setup...
    "%ISCC_EXE%" "installer.iss"
    echo [SUCCESS] Установщик готов: windows\dist_installer\ProjectDesignApp_Setup.exe
) else (
    echo [INFO] Inno Setup 6 не найден на ПК.
    echo       Готовая программа доступна сразу: windows\dist\ProjectDesignApp\ProjectDesignApp.exe
    echo       Для создания Setup.exe установите Inno Setup 6 и скомпилируйте windows\installer.iss
)
if /i not "%~1"=="--batch" pause
