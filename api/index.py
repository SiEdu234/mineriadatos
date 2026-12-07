"""Entrypoint WSGI para Vercel (Taller de estudio EduRABSA - Grupo 8)."""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ESTUDIO_DIR = ROOT_DIR / "Estudio"

if str(ESTUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(ESTUDIO_DIR))

from app import create_app

app = create_app(root=ROOT_DIR)
