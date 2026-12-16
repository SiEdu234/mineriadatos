"""Entrypoint WSGI para desplegar Autonomo/Estudio en Vercel."""
import sys
from pathlib import Path

AUTONOMO_ROOT = Path(__file__).resolve().parent.parent
ESTUDIO_DIR = AUTONOMO_ROOT / "Estudio"

if str(ESTUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(ESTUDIO_DIR))

from app import create_app

app = create_app(root=AUTONOMO_ROOT)
