"""Carga visitas de ejemplo (imágenes del reporte demo del notebook) para probar la bandeja del odontólogo.

Uso:  .venv/bin/python app/cargar_demo.py   (o el botón «Cargar 5 fotos de ejemplo» en la bandeja vacía)
"""
import base64
import re
from pathlib import Path

import cv2
import numpy as np

import pipeline as pl
import registro as reg

REPORTE = Path(__file__).parent.parent / "entregables" / "reporte_odontologo_demo.html"
PACIENTES = [("1001", "Ana Torres", ["Sangrado de encías"]), ("1002", "Luis Mejía", []),
             ("1003", "Carla Ríos", ["Herida o llaga que no sana", "Dolor"])]
ORDEN = [(0, 0), (1, 3), (2, 5), (0, 6), (1, 4)]   # (paciente, imagen del reporte)


def cargar():
    imgs = re.findall(r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)", REPORTE.read_text(encoding="utf-8"))
    for p, i in ORDEN:
        pid, nombre, sintomas = PACIENTES[p]
        img = cv2.imdecode(np.frombuffer(base64.b64decode(imgs[i]), np.uint8), cv2.IMREAD_COLOR)
        res = pl.analizar(img, reg.ultima_valida(pid))
        reg.guardar_visita(pid, nombre, sintomas, "", img, res)
        print(pid, res["nivel"], res["motivos"])


if __name__ == "__main__":
    cargar()
