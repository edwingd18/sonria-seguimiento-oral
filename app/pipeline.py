"""Pipeline de visión: calidad de la foto -> detección YOLOv8 (ONNX) -> hallazgos -> nivel de alerta.

Es la misma lógica del notebook (secciones 8 y 9), sin depender de ultralytics/torch:
el modelo exportado a ONNX corre con onnxruntime, así la app es liviana y fácil de desplegar.
"""
from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

RUTA_MODELO = Path(__file__).parent / "modelo" / "dental_yolov8_best.onnx"
IMGSZ = 640

# ------------------------------------------------------------------ PARÁMETROS (a validar con un odontólogo)
CONF_MIN = 0.25          # confianza mínima para mostrar un hallazgo (CONF_VIS del notebook)
CONF_ALERTA = 0.50       # confianza mínima para que un hallazgo "alta" dispare ROJO
IOU_NMS = 0.50           # supresión no máxima
CRECIMIENTO_ALERTA = 0.25  # +25 % de área de riesgo respecto a la visita anterior -> ROJO
DELTA_AREA_MIN = 0.5       # ...y al menos +0.5 puntos porcentuales (evita ruido de encuadre)

UMBRAL_NITIDEZ = 20.0    # varianza del Laplaciano; en el notebook se calibra con el percentil 5 del dataset
BRILLO_MIN, BRILLO_MAX, LADO_MIN = 40, 215, 320

# Clase del modelo -> (severidad, nombre para el odontólogo)
POLITICA = {
    "caries":     ("alta",  "Posible caries"),
    "ulcer":      ("alta",  "Úlcera / lesión de mucosa"),
    "cancer":     ("alta",  "Lesión sospechosa (descartar malignidad)"),
    "gingivitis": ("media", "Posible gingivitis"),
    "calculus":   ("media", "Sarro (cálculo dental)"),
}
ORDEN_SEV = {"alta": 2, "media": 1, "informativa": 0}
COLOR_SEV_BGR = {"alta": (40, 40, 214), "media": (20, 140, 240), "informativa": (200, 120, 60)}

ACCION = {
    "ROJO": "Priorizar revisión (cita presencial sugerida)",
    "AMARILLO": "Revisión remota y nueva foto de control",
    "VERDE": "Seguimiento remoto de rutina",
    "REPETIR FOTO": "Pedir al paciente una nueva foto",
}
COLOR_NIVEL = {"ROJO": "#d62828", "AMARILLO": "#e08e0b", "VERDE": "#2a9d4b", "REPETIR FOTO": "#6c757d"}
PRIORIDAD_NIVEL = {"ROJO": 0, "AMARILLO": 1, "REPETIR FOTO": 2, "VERDE": 3}


# ------------------------------------------------------------------ MODELO
@lru_cache(maxsize=1)
def cargar_modelo():
    sesion = ort.InferenceSession(str(RUTA_MODELO), providers=["CPUExecutionProvider"])
    meta = sesion.get_modelmeta().custom_metadata_map
    nombres = {int(k): v for k, v in ast.literal_eval(meta["names"]).items()}
    return sesion, nombres


def letterbox(img_bgr, tam=IMGSZ):
    h, w = img_bgr.shape[:2]
    r = min(tam / h, tam / w)
    nw, nh = round(w * r), round(h * r)
    px, py = (tam - nw) / 2, (tam - nh) / 2
    redim = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = round(py - 0.1), round(px - 0.1)
    lienzo = cv2.copyMakeBorder(redim, top, tam - nh - top, left, tam - nw - left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return lienzo, r, left, top


def detectar(img_bgr, conf_min=CONF_MIN, iou=IOU_NMS):
    """Devuelve [(cls, conf, [x1, y1, x2, y2])] en píxeles de la imagen original."""
    sesion, _ = cargar_modelo()
    lienzo, r, px, py = letterbox(img_bgr)
    x = cv2.cvtColor(lienzo, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    salida = sesion.run(None, {sesion.get_inputs()[0].name: x})[0][0].T   # (8400, 4 + n_clases)
    puntajes = salida[:, 4:]
    cls = puntajes.argmax(1)
    conf = puntajes[np.arange(len(cls)), cls]
    m = conf >= conf_min
    if not m.any():
        return []
    cxcywh, cls, conf = salida[m, :4], cls[m], conf[m]
    xywh = np.column_stack([cxcywh[:, 0] - cxcywh[:, 2] / 2, cxcywh[:, 1] - cxcywh[:, 3] / 2,
                            cxcywh[:, 2], cxcywh[:, 3]])
    idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), conf.tolist(), cls.tolist(), conf_min, iou)
    H, W = img_bgr.shape[:2]
    dets = []
    for i in np.array(idx).flatten():
        x1, y1, w, h = xywh[i]
        x1, y1 = (x1 - px) / r, (y1 - py) / r
        x2, y2 = x1 + w / r, y1 + h / r
        caja = [float(np.clip(x1, 0, W)), float(np.clip(y1, 0, H)), float(np.clip(x2, 0, W)), float(np.clip(y2, 0, H))]
        dets.append((int(cls[i]), float(conf[i]), caja))
    return sorted(dets, key=lambda d: -d[1])


# ------------------------------------------------------------------ CALIDAD DE LA FOTO (etapa 2)
def evaluar_calidad(img_bgr):
    gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    nitidez = float(cv2.Laplacian(gris, cv2.CV_64F).var())
    brillo = float(gris.mean())
    alto, ancho = img_bgr.shape[:2]
    problemas = []
    if nitidez < UMBRAL_NITIDEZ:
        problemas.append("la foto está borrosa")
    if brillo < BRILLO_MIN:
        problemas.append("la foto está muy oscura")
    if brillo > BRILLO_MAX:
        problemas.append("la foto tiene demasiada luz")
    if min(alto, ancho) < LADO_MIN:
        problemas.append("la foto tiene muy poca resolución")
    return dict(ok=not problemas, problemas=problemas, nitidez=round(nitidez, 1),
                brillo=round(brillo, 1), alto=alto, ancho=ancho)


# ------------------------------------------------------------------ POSPROCESO Y ALERTA (etapas 4 y 5)
def construir_hallazgos(dets, W, H):
    _, nombres = cargar_modelo()
    hallazgos = []
    for cls, conf, (x1, y1, x2, y2) in dets:
        clase = nombres[cls]
        sev, etiqueta = POLITICA.get(clase, ("informativa", clase))
        hallazgos.append(dict(cls=cls, clase=clase, etiqueta=etiqueta, severidad=sev, conf=round(conf, 3),
                              bbox=[round(v, 1) for v in (x1, y1, x2, y2)],
                              area_pct=round(100 * (x2 - x1) * (y2 - y1) / (W * H), 3)))
    return sorted(hallazgos, key=lambda h: (-ORDEN_SEV[h["severidad"]], -h["conf"]))


def resumir(hallazgos):
    riesgo = [h for h in hallazgos if ORDEN_SEV[h["severidad"]] > 0]
    return dict(n_hallazgos=len(hallazgos), n_riesgo=len(riesgo),
                area_riesgo_pct=round(min(100.0, sum(h["area_pct"] for h in riesgo)), 3),
                clases_riesgo=sorted({h["clase"] for h in riesgo}))


def evaluar_alerta(calidad, hallazgos, resumen, previa=None):
    """Nivel de alerta de la visita, usando la visita válida anterior si existe."""
    if not calidad["ok"]:
        return "REPETIR FOTO", ["calidad insuficiente: " + ", ".join(calidad["problemas"])]
    firmes = [h for h in hallazgos if h["severidad"] == "alta" and h["conf"] >= CONF_ALERTA]
    dudosas = [h for h in hallazgos if h["severidad"] == "alta" and h["conf"] < CONF_ALERTA]
    medias = [h for h in hallazgos if h["severidad"] == "media"]
    motivos = []
    if firmes:
        nivel = "ROJO"
        motivos.append("hallazgo(s) de severidad alta: " + ", ".join(sorted({h["etiqueta"] for h in firmes})))
    elif dudosas or medias:
        nivel = "AMARILLO"
        if dudosas:
            motivos.append("hallazgo de severidad alta con confianza baja: " + ", ".join(sorted({h["etiqueta"] for h in dudosas})))
        if medias:
            motivos.append("hallazgo(s) de severidad media: " + ", ".join(sorted({h["etiqueta"] for h in medias})))
    else:
        nivel = "VERDE"
        motivos.append("el modelo no encontró hallazgos de riesgo")

    if previa is not None:
        a0, a1 = previa["area_riesgo_pct"], resumen["area_riesgo_pct"]
        if a0 > 0 and a1 - a0 >= DELTA_AREA_MIN and (a1 - a0) / a0 >= CRECIMIENTO_ALERTA:
            nivel = "ROJO"
            motivos.append(f"el área de riesgo creció de {a0:.2f}% a {a1:.2f}% desde la visita del {previa['fecha'][:10]}")
        nuevas = set(resumen["clases_riesgo"]) - set(previa["clases_riesgo"])
        if nuevas:
            if nivel == "VERDE":
                nivel = "AMARILLO"
            motivos.append("aparece(n) hallazgo(s) que no estaban en la visita anterior: "
                           + ", ".join(POLITICA.get(c, (None, c))[1] for c in sorted(nuevas)))
    return nivel, motivos


def anotar(img_bgr, hallazgos):
    out = img_bgr.copy()
    grosor = max(2, round(min(out.shape[:2]) / 250))
    escala = max(0.5, min(out.shape[:2]) / 900)
    for n, h in enumerate(hallazgos, 1):
        x1, y1, x2, y2 = map(int, h["bbox"])
        color = COLOR_SEV_BGR[h["severidad"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, grosor)
        txt = f"{n}. {h['clase']} {h['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, escala, 2)
        yt = max(y1, th + 8)
        cv2.rectangle(out, (x1, yt - th - 8), (x1 + tw + 8, yt), color, -1)
        cv2.putText(out, txt, (x1 + 4, yt - 5), cv2.FONT_HERSHEY_SIMPLEX, escala, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def analizar(img_bgr, previa=None):
    """Flujo completo de una foto. Devuelve todo lo que se guarda en el registro."""
    calidad = evaluar_calidad(img_bgr)
    hallazgos = construir_hallazgos(detectar(img_bgr), img_bgr.shape[1], img_bgr.shape[0]) if calidad["ok"] else []
    resumen = resumir(hallazgos)
    nivel, motivos = evaluar_alerta(calidad, hallazgos, resumen, previa)
    return dict(calidad=calidad, hallazgos=hallazgos, resumen=resumen, nivel=nivel,
                motivos=motivos, accion=ACCION[nivel], anotada=anotar(img_bgr, hallazgos))
