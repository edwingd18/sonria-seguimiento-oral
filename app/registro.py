"""Registro de visitas por paciente (SQLite) + revisión del odontólogo."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import cv2

DATA_DIR = Path(__file__).parent / "datos"
FOTOS_DIR = DATA_DIR / "fotos"
DB = DATA_DIR / "seguimiento.db"

ESQUEMA = """
CREATE TABLE IF NOT EXISTS visitas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paciente_id TEXT NOT NULL,
    paciente_nombre TEXT,
    fecha TEXT NOT NULL,
    sintomas TEXT,
    nota_paciente TEXT,
    foto TEXT, foto_anotada TEXT,
    calidad_ok INTEGER, calidad_json TEXT,
    n_hallazgos INTEGER, n_riesgo INTEGER, area_riesgo_pct REAL, clases_riesgo TEXT,
    nivel TEXT, motivos TEXT, accion TEXT, hallazgos_json TEXT,
    estado TEXT DEFAULT 'pendiente',
    revision_json TEXT,
    fecha_revision TEXT
)"""


def _con():
    FOTOS_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.execute(ESQUEMA)
    return con


def _fila(r):
    d = dict(r)
    for k in ("sintomas", "calidad_json", "clases_riesgo", "motivos", "hallazgos_json", "revision_json"):
        d[k] = json.loads(d[k]) if d.get(k) else ([] if k != "revision_json" and k != "calidad_json" else None)
    return d


def ultima_valida(paciente_id):
    with _con() as con:
        r = con.execute("SELECT fecha, area_riesgo_pct, clases_riesgo FROM visitas "
                        "WHERE paciente_id=? AND calidad_ok=1 ORDER BY fecha DESC, id DESC LIMIT 1",
                        (paciente_id,)).fetchone()
    if r is None:
        return None
    return dict(fecha=r["fecha"], area_riesgo_pct=r["area_riesgo_pct"], clases_riesgo=json.loads(r["clases_riesgo"]))


def guardar_visita(paciente_id, nombre, sintomas, nota, img_bgr, res):
    fecha = datetime.now().isoformat(timespec="seconds")
    sello = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    foto, anot = FOTOS_DIR / f"{paciente_id}_{sello}.jpg", FOTOS_DIR / f"{paciente_id}_{sello}_anotada.jpg"
    with _con() as con:
        cv2.imwrite(str(foto), img_bgr)
        cv2.imwrite(str(anot), res["anotada"])
        r = res["resumen"]
        cur = con.execute(
            "INSERT INTO visitas (paciente_id, paciente_nombre, fecha, sintomas, nota_paciente, foto, foto_anotada, "
            "calidad_ok, calidad_json, n_hallazgos, n_riesgo, area_riesgo_pct, clases_riesgo, nivel, motivos, accion, "
            "hallazgos_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (paciente_id, nombre, fecha, json.dumps(sintomas, ensure_ascii=False), nota, foto.name, anot.name,
             int(res["calidad"]["ok"]), json.dumps(res["calidad"]), r["n_hallazgos"], r["n_riesgo"],
             r["area_riesgo_pct"], json.dumps(r["clases_riesgo"]), res["nivel"],
             json.dumps(res["motivos"], ensure_ascii=False), res["accion"],
             json.dumps(res["hallazgos"], ensure_ascii=False)))
        return cur.lastrowid


def visitas(paciente_id=None):
    with _con() as con:
        if paciente_id:
            filas = con.execute("SELECT * FROM visitas WHERE paciente_id=? ORDER BY fecha, id", (paciente_id,)).fetchall()
        else:
            filas = con.execute("SELECT * FROM visitas ORDER BY fecha DESC, id DESC").fetchall()
    return [_fila(f) for f in filas]


def visita(visita_id):
    with _con() as con:
        f = con.execute("SELECT * FROM visitas WHERE id=?", (visita_id,)).fetchone()
    return _fila(f) if f else None


def guardar_revision(visita_id, revision: dict):
    with _con() as con:
        con.execute("UPDATE visitas SET estado='revisado', revision_json=?, fecha_revision=? WHERE id=?",
                    (json.dumps(revision, ensure_ascii=False), datetime.now().isoformat(timespec="seconds"), visita_id))


def ruta_foto(nombre):
    return FOTOS_DIR / nombre
