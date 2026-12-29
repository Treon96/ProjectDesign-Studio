# Windows-версия — Запуск, `.exe` и установщик

Папка содержит сценарии запуска и сборки **ProjectDesign Studio** под Windows 10/11.

## 1. Запуск из исходников

- **Локальный режим (`127.0.0.1:8765`):** запустите `Запустить приложение (Windows).bat` или `python run_desktop.py` — откроется отдельное нативное окно **Edge WebView2** (`pywebview`, с автоматическим fallback на Edge/Chrome `--app`, если WebView2 недоступен).
- **LAN-режим для Android (`0.0.0.0:8765`):** запустите `Запустить сервер для Android (Wi-Fi LAN).bat` — в консоли отобразится локальный Wi-Fi адрес (`http://192.168.x.x:8765`).
  > Внимание: LAN-режим сейчас работает без токена аутентификации и рассчитан на доверенную домашнюю Wi-Fi сеть.

## 2. Сборка standalone `.exe` и установщика (`Setup.exe`)

Запустите `build_windows.bat` (или `build_windows.bat --batch` без паузы):
1. Пересоберёт `windows/dist/ProjectDesignApp/ProjectDesignApp.exe` (`console=False`, иконка `app_icon.ico`, **без `.env` внутри дистрибутива**) по [ProjectDesignApp.spec](ProjectDesignApp.spec).
2. При установленном **Inno Setup 6** (`ISCC.exe`) скомпилирует [installer.iss](installer.iss) в `windows/dist_installer/ProjectDesignApp_Setup.exe` с ярлыками на Рабочем столе и в меню «Пуск».

## 3. Данные и окружение

- В собранном `.exe`-режиме временные сессии (`runtime_media/`), явно сохранённые проекты (`saved_projects/`), результаты (`Project_Results/`) и журнал запуска (`logs/app.log`) хранятся в `%LocalAppData%\ProjectDesignApp\`.
- Веса нейросетей считываются из переменной окружения `HF_HOME` (при её отсутствии используется стандартный кэш Hugging Face). Для локального рендера требуется совместимый GPU NVIDIA (CUDA).
- Опциональный файл `.env` в корне репозитория (или в `%LocalAppData%\ProjectDesignApp\`) включает облачный AI-анализ; в установщик и `.exe` файл `.env` не включается.
- Для Wi-Fi доступа с Android из `.exe`: `ProjectDesignApp.exe --lan`.
- Для проверки только API-сервера без GUI-окна: `ProjectDesignApp.exe --server-only`.
