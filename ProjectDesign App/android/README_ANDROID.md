# Android-версия — Мобильный клиент и сборка `.apk`

Нейросети (Stable Diffusion / CUDA) работают на ПК, а смартфон на Android выступает лёгким клиентом: снимает фото и видео помещения, работает с 3D-расстановкой, каталогом ракурсов, коллажами и PDF.

## Вариант А: Запуск по Wi-Fi (без сборки `.apk`)

1. На ПК запустите `ProjectDesign App\windows\Запустить сервер для Android (Wi-Fi LAN).bat`.
2. В консоли (или в интерфейсе ПК по кнопке `Студия / Сеть`) появится адрес вида `http://192.168.X.X:8765`.
3. Откройте этот адрес в Chrome на Android (телефон и ПК должны находиться в одной домашней Wi-Fi сети). Благодаря [manifest.json](../frontend/manifest.json) сайт можно добавить на главный экран как отдельное приложение.

> Примечание: в текущей версии LAN-сервер не требует токена для упрощения подключения в домашней сети; добавление опционального токена запланировано на будущее (см. [../../AI_REVIEW.md](../../AI_REVIEW.md), пункт `A-01`).

## Вариант Б: Сборка нативного `.apk` (Capacitor + JDK 17 / Android SDK 34)

1. Нативный проект Capacitor в `android/android/` уже создан (`CAMERA` + `INTERNET` + `usesCleartextTraffic="true"`, `compileSdkVersion = 34`, `targetSdkVersion = 34`). Веб-интерфейс и все **54 `.glb`-модели** синхронизируются локальной командой:
   ```powershell
   & "ProjectDesign App\android\node_modules\.bin\cap.cmd" sync android
   ```
2. **Локальная сборка:** требуются **Eclipse Temurin JDK 17+** (`JAVA_HOME`) и **Android SDK Command-Line Tools / API 34** (`ANDROID_HOME`, пакеты `platform-tools`, `platforms;android-34`, `build-tools;34.0.0`). Запустите:
   ```powershell
   cd "ProjectDesign App\android\android"
   .\gradlew.bat assembleDebug
   ```
   (или `build_android.bat` в папке `android/`). Готовый файл появится в `android\app\build\outputs\apk\debug\app-debug.apk`.
3. **Автоматическая сборка в облаке (GitHub Actions):** workflow [`.github/workflows/build-android.yml`](../../.github/workflows/build-android.yml) собирает `ProjectDesignApp-debug.apk` без установки Android Studio на ПК — достаточно открыть вкладку **Actions → Build Android APK** и скачать артефакт.
4. В установленном `.apk` откройте `Студия / Сеть`, укажите `http://<IP_вашего_ПК>:8765` и нажмите **«Сохранить и переподключить»**.
