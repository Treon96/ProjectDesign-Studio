"""
Нативный Windows Desktop-лаунчер для ProjectDesign Studio (Edge WebView2, без терминала и браузера).
Поддерживает:
  - Нативное окно Windows через pywebview (Edge WebView2) с корректным закрытием сервера
  - Режим --lan для доступа с Android-клиента по домашней Wi-Fi сети (0.0.0.0:8765)
  - Безопасную работу с console=False (логирование в %LOCALAPPDATA%\\ProjectDesignApp\\logs\\app.log)
  - Автоматический fallback на Edge/Chrome --app, если pywebview недоступен
"""
import argparse
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser


def resolve_paths() -> tuple[str, str]:
    """Определяет пути APP_DIR и REPO_ROOT как в исходниках, так и внутри PyInstaller."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base = sys._MEIPASS  # type: ignore[attr-defined]
        app_dir = os.path.join(base, "ProjectDesign App")
        if not os.path.isdir(app_dir):
            app_dir = base
        return app_dir, base

    app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    repo_root = os.path.dirname(app_dir)
    return app_dir, repo_root


def resolve_logs_dir() -> str:
    if getattr(sys, "frozen", False):
        local_app = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        d = os.path.join(local_app, "ProjectDesignApp", "logs")
    else:
        d = os.path.join(APP_DIR, "logs")
    os.makedirs(d, exist_ok=True)
    return d


def resolve_webview_data_dir() -> str:
    """Постоянное хранилище Edge WebView2 (localStorage, настройки темы и т.п.)."""
    if getattr(sys, "frozen", False):
        local_app = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        d = os.path.join(local_app, "ProjectDesignApp", "webview_data")
    else:
        d = os.path.join(APP_DIR, "webview_data")
    os.makedirs(d, exist_ok=True)
    return d


class _SafeLogStream:
    """Потокобезопасный файловый поток для sys.stdout/sys.stderr в режиме без консоли."""

    _is_safe_file_stream = True
    encoding = "utf-8"

    def __init__(self, log_path: str) -> None:
        self._log_path = log_path
        self._lock = threading.Lock()
        self._fh = open(log_path, "a", encoding="utf-8", errors="replace", buffering=1)

    def write(self, data) -> int:
        if not data:
            return 0
        text = data if isinstance(data, str) else data.decode("utf-8", errors="replace")
        with self._lock:
            try:
                self._fh.write(text)
                self._fh.flush()
            except Exception:
                pass
        return len(text)

    def flush(self) -> None:
        with self._lock:
            try:
                self._fh.flush()
            except Exception:
                pass

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        raise OSError("SafeLogStream has no OS file descriptor")


def _disable_windows_console_quick_edit() -> None:
    """Отключает режим QuickEdit в консоли Windows, чтобы клик по окну не замораживал Python/tqdm."""
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        STD_INPUT_HANDLE = -10
        ENABLE_QUICK_EDIT_MODE = 0x0040
        ENABLE_EXTENDED_FLAGS = 0x0080
        handle = kernel32.GetStdHandle(STD_INPUT_HANDLE)
        if not handle or handle == -1:
            return
        mode = ctypes.c_uint32(0)
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            new_mode = (mode.value & ~ENABLE_QUICK_EDIT_MODE) | ENABLE_EXTENDED_FLAGS
            kernel32.SetConsoleMode(handle, new_mode)
    except Exception:
        pass


APP_DIR, REPO_ROOT = resolve_paths()
for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _setup_safe_logging() -> logging.Logger:
    """Настраивает файловый лог и защищает stdout/stderr от None при console=False / pythonw.exe."""
    logs_dir = resolve_logs_dir()
    log_file = os.path.join(logs_dir, "app.log")
    if sys.stdout is None:
        sys.stdout = _SafeLogStream(log_file)  # type: ignore[assignment]
    elif hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if sys.stderr is None:
        sys.stderr = _SafeLogStream(log_file)  # type: ignore[assignment]
    elif hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8")],
    )
    return logging.getLogger("ProjectDesignDesktop")


def get_lan_ipv4_addresses() -> list[str]:
    """Возвращает локальные IPv4-адреса ПК в сети (для подключения Android)."""
    found: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                found.append(ip)
    except Exception:
        pass
    try:
        _, _, ips = socket.gethostbyname_ex(socket.gethostname())
        for ip in ips:
            if ip and not ip.startswith("127.") and ip not in found:
                found.append(ip)
    except Exception:
        pass
    return found


def is_app_running(host: str, port: int) -> bool:
    """Проверяет, запущен ли уже наш сервер ProjectDesign App на указанном порту."""
    check_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{check_host}:{port}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=0.6) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("app") == "ProjectDesign App"
    except Exception:
        pass
    return False


def wait_server_ready(port: int, timeout_s: float = 25.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if is_app_running("127.0.0.1", port):
            return True
        time.sleep(0.15)
    return False


def find_free_port(host: str = "127.0.0.1", preferred: int = 8765) -> int:
    """Находит свободный порт (или переиспользует preferred, если свободен)."""
    probe_host = "127.0.0.1" if host == "0.0.0.0" else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex((probe_host, preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((probe_host, 0))
        return int(s.getsockname()[1])


def open_browser_app_fallback(url: str) -> None:
    """Fallback-открытие через Edge/Chrome --app, если pywebview недоступен."""
    candidates = [
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
    ]
    for exe in candidates:
        if exe and os.path.isfile(exe):
            try:
                subprocess.Popen([exe, f"--app={url}", "--window-size=1500,940"])
                return
            except Exception:
                pass
    webbrowser.open(url)


def run_native_window(url: str, title: str, logger: logging.Logger, on_close=None) -> bool:
    """Открывает нативное окно Windows на базе Edge WebView2 (без консоли и браузерного интерфейса)."""
    try:
        import webview  # type: ignore
    except Exception as exc:
        logger.warning("pywebview unavailable (%s), falling back to --app window", exc)
        return False

    try:
        icon_path = os.path.join(APP_DIR, "windows", "app_icon.ico")
        if not os.path.isfile(icon_path):
            icon_path = os.path.join(REPO_ROOT, "ProjectDesign App", "windows", "app_icon.ico")
        win = webview.create_window(
            title=title,
            url=url,
            width=1500,
            height=940,
            min_size=(1024, 680),
            background_color="#0B0E11",
            confirm_close=False,
            text_select=True,
        )
        if on_close is not None:
            win.events.closed += on_close
        webview.start(
            gui="edgechromium",
            debug=False,
            private_mode=False,
            storage_path=resolve_webview_data_dir(),
            icon=icon_path if os.path.isfile(icon_path) else None,
        )
        return True
    except Exception as exc:
        logger.exception("Native WebView2 window failed (%s), falling back to --app window", exc)
        return False


def main(argv: list[str] | None = None) -> None:
    _disable_windows_console_quick_edit()
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    logger = _setup_safe_logging()
    parser = argparse.ArgumentParser(description="ProjectDesign Studio — Native Windows Desktop App")
    parser.add_argument("--lan", action="store_true", help="Слушать 0.0.0.0 для доступа с Android по Wi-Fi")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PROJECTDESIGN_PORT", "8765")), help="Порт сервера")
    parser.add_argument("--no-browser", "--server-only", dest="server_only", action="store_true", help="Только сервер без окна")
    parser.add_argument("--browser-fallback", action="store_true", help="Открыть через Edge/Chrome --app вместо WebView2")
    args = parser.parse_args(argv)

    lan_mode = args.lan or os.environ.get("PROJECTDESIGN_LAN", "").strip() in ("1", "true", "yes")
    host = "0.0.0.0" if lan_mode else os.environ.get("PROJECTDESIGN_HOST", "127.0.0.1")
    port = args.port

    # Если сервер уже запущен — просто открываем окно приложения без дублирования VRAM
    if is_app_running(host, port):
        open_url = f"http://127.0.0.1:{port}"
        logger.info("Existing server detected at %s", open_url)
        if not args.server_only:
            if args.browser_fallback or not run_native_window(open_url, "ProjectDesign Studio", logger):
                open_browser_app_fallback(open_url)
        return

    port = find_free_port(host, port)
    local_url = f"http://127.0.0.1:{port}"
    logger.info("Starting ProjectDesign Studio server on %s:%s", host, port)
    if lan_mode:
        lan_ips = get_lan_ipv4_addresses()
        has_real_console = sys.stdout is not None and not getattr(sys.stdout, "_is_safe_file_stream", False)
        for ip in lan_ips:
            lan_url = f"http://{ip}:{port}"
            logger.info("Android Wi-Fi LAN URL: %s", lan_url)
            if has_real_console:
                try:
                    print(f"Android Wi-Fi LAN URL: {lan_url}", flush=True)
                except Exception:
                    pass

    import uvicorn
    from backend.main import app

    config = uvicorn.Config(
        app=app,
        host=host,
        port=port,
        log_level="warning",
        log_config=None,
    )
    server = uvicorn.Server(config)

    if args.server_only:
        server.run()
        return

    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()
    wait_server_ready(port, timeout_s=30.0)

    def _shutdown_server():
        logger.info("Window closed — shutting down uvicorn server cleanly")
        server.should_exit = True

    title = "ProjectDesign Studio (Wi-Fi LAN)" if lan_mode else "ProjectDesign Studio"
    used_native = False
    if not args.browser_fallback:
        used_native = run_native_window(local_url, title, logger, on_close=_shutdown_server)

    if used_native:
        server.should_exit = True
        srv_thread.join(timeout=4.0)
        return

    # Fallback: Edge/Chrome --app (сервер работает, пока процесс жив)
    open_browser_app_fallback(local_url)
    try:
        while srv_thread.is_alive():
            srv_thread.join(timeout=1.0)
    except KeyboardInterrupt:
        server.should_exit = True
        srv_thread.join(timeout=4.0)


if __name__ == "__main__":
    main()
