"""Inicia el servidor Flask del dashboard ASSISTments y abre el navegador."""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
URL = "http://127.0.0.1:5004"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ready():
    try:
        with opener.open(URL + "/api/info", timeout=1) as response:
            return bool(json.load(response).get("ok"))
    except (OSError, ValueError, urllib.error.URLError):
        return False


def main():
    process = None
    if not ready():
        flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP) if sys.platform == "win32" else 0
        with (BASE_DIR / "servidor.log").open("a", encoding="utf-8") as out, \
             (BASE_DIR / "servidor-error.log").open("a", encoding="utf-8") as err:
            process = subprocess.Popen(
                [sys.executable, str(BASE_DIR / "app.py")],
                cwd=BASE_DIR,
                stdout=out,
                stderr=err,
                stdin=subprocess.DEVNULL,
                creationflags=flags,
                close_fds=True,
            )
        print("Iniciando ASSISTments Dashboard en " + URL + " ...")
        for _ in range(80):
            if ready():
                break
            if process.poll() is not None:
                print("No se pudo iniciar. Revisa servidor-error.log.")
                return 1
            time.sleep(0.4)
        else:
            print("El servidor tarda en responder. Revisa servidor-error.log.")
            return 1
    print("Dashboard disponible en " + URL)
    webbrowser.open(URL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
