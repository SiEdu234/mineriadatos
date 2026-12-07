"""Abre la guía cuando su servidor local está disponible."""
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

BASE = Path(__file__).resolve().parent
URL = "http://127.0.0.1:5002"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ready():
    try:
        with opener.open(URL + "/api/lab/config", timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


def main():
    if not ready():
        flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP) if sys.platform == "win32" else 0
        with (BASE / "servidor.log").open("a", encoding="utf-8") as out, (BASE / "servidor-error.log").open("a", encoding="utf-8") as err:
            process = subprocess.Popen([sys.executable, str(BASE / "app.py")], cwd=BASE,
                stdin=subprocess.DEVNULL, stdout=out, stderr=err, creationflags=flags, close_fds=True)
        for _ in range(120):
            if ready():
                break
            if process.poll() is not None:
                print("No se pudo iniciar. Revisa servidor-error.log e instala requirements.txt.")
                return 1
            time.sleep(.5)
        else:
            print("El servidor no responde todavía. Revisa servidor-error.log.")
            return 1
    print("Guía disponible en " + URL)
    webbrowser.open(URL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
