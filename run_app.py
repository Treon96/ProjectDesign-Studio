import os
import sys
import subprocess
import time
import webbrowser
import socket
import logging
import atexit
import shutil

# Сохранить текущую директорию
original_cwd = os.getcwd()


def wait_for_server(port: int, timeout: int = 30) -> bool:
    """Ждёт, пока Streamlit-сервер не станет доступен на указанном порту."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            time.sleep(1)
    return False


def find_free_port(start_port: int, tries: int = 5) -> int:
    """Ищет свободный порт, начиная с start_port."""
    for offset in range(tries):
        port = start_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return start_port


# --- Порт ---
DEFAULT_PORT = 8501
try:
    port = find_free_port(DEFAULT_PORT)
except Exception as exc:
    print(f"Failed to find free port: {exc}")
    sys.exit(1)

# --- Логирование ---
if getattr(sys, "frozen", False):
    # Запуск из exe — лог рядом с exe
    base_dir = os.path.dirname(sys.executable)
else:
    # Запуск из исходников
    base_dir = os.path.abspath(os.path.dirname(__file__))

log_path = os.path.join(base_dir, "run_app.log")
logging.basicConfig(
    filename=log_path,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logging.info("Launching Streamlit on port %s", port)

# --- Запуск Streamlit ---
cmd = [
    sys.executable,
    "-m", "streamlit", "run", "app.py",
    "--server.headless", "true",
    "--server.enableCORS", "false",
    "--server.port", str(port),
]

with open(log_path, "a", encoding="utf-8") as log_file:
    process = subprocess.Popen(cmd, stdout=log_file, stderr=log_file)

# --- Открыть браузер когда сервер готов ---
if wait_for_server(port):
    webbrowser.open(f"http://localhost:{port}")
else:
    logging.error("Streamlit failed to start on port %s", port)
    process.terminate()
    sys.exit(1)

# --- Ждём завершения процесса ---
try:
    process.wait()
finally:
    logging.info("Streamlit process terminated.")
    logging.shutdown()
    if getattr(sys, "_MEIPASS", None):
        try:
            shutil.rmtree(sys._MEIPASS, ignore_errors=True)
        except Exception:
            pass
    try:
        os.chdir(original_cwd)
    except Exception:
        pass
