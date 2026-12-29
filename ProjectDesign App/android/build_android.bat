@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo === ProjectDesign App — Подготовка и сборка Android (Capacitor) ===

where npm >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Node.js / npm не найден в PATH.
    pause
    exit /b 1
)

if not exist "node_modules" (
    echo [1/4] Установка зависимостей Capacitor...
    call npm install
    if errorlevel 1 exit /b 1
) else (
    echo [1/4] node_modules уже установлены.
)

if not exist "android" (
    echo [2/4] Инициализация Android-проекта Capacitor...
    call npx cap add android
    if errorlevel 1 exit /b 1
) else (
    echo [2/4] Папка android уже существует.
)

echo [3/4] Синхронизация фронтенда (../frontend) в Android...
call npx cap sync android
if errorlevel 1 exit /b 1

if defined ANDROID_HOME (
    echo [4/4] Сборка app-debug.apk через Gradle...
    pushd android
    call gradlew.bat assembleDebug
    popd
    if exist "android\app\build\outputs\apk\debug\app-debug.apk" (
        echo [SUCCESS] APK собран: android\android\app\build\outputs\apk\debug\app-debug.apk
    )
) else (
    echo [INFO] ANDROID_HOME / Android Studio SDK не настроен на этом ПК.
    echo        Веб-ресурсы синхронизированы. Для сборки APK откройте папку в Android Studio:
    echo        npm run cap:open
)
if /i not "%~1"=="--batch" pause
