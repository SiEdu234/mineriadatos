"""Entrypoint WSGI para Vercel (Dashboard de predicción EduRABSA - Grupo 8)."""
import sys
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent.parent

if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from app import create_app

app = create_app()
