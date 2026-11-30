"""Carga visitas de ejemplo para probar la bandeja del odontólogo.

Toma las fotos que pongas en app/ejemplos/ (fotos ORIGINALES, sin cajas dibujadas; por ejemplo,
imágenes de la partición de prueba del dataset) y las envía como si fueran de 3 pacientes.

Uso:  .venv/bin/python app/cargar_demo.py   (o el botón «Cargar fotos de ejemplo» en la bandeja vacía)
"""
from pathlib import Path

import cv2

import pipeline as pl
import registro as reg

CARPETA = Path(__file__).parent / "ejemplos"
PACIENTES = [("1001", "Ana Torres", ["Sangrado de encías"]), ("1002", "Luis Mejía", []),
             ("1003", "Carla Ríos", ["Llaga que no sana", "Dolor"])]


def fotos():
    return sorted(p for p in CARPETA.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))


def cargar():
    for n, ruta in enumerate(fotos()):
        pid, nombre, sintomas = PACIENTES[n % len(PACIENTES)]
        img = cv2.imread(str(ruta))
        if img is None:
            continue
        res = pl.analizar(img, reg.ultima_valida(pid))
        if res["calidad"]["ok"]:
            reg.guardar_visita(pid, nombre, sintomas, "", img, res)
        print(ruta.name, pid, res["nivel"])


if __name__ == "__main__":
    cargar()
