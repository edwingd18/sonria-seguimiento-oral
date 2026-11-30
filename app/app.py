"""SonrIA · Seguimiento oral remoto.

Paciente: toma o sube una foto de su boca -> la app revisa la calidad -> el modelo YOLOv8 la analiza
-> la visita queda en la bandeja del odontólogo con un nivel de prioridad.
Odontólogo: ve las fotos priorizadas, las detecciones del modelo y el historial, y registra SU conclusión
(confirma o descarta cada hallazgo, define la conducta). El paciente ve esa respuesta en "Mis envíos".

Ejecutar:  streamlit run app/app.py
"""
from __future__ import annotations

import base64
import os
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import cargar_demo
import pipeline as pl
import registro as reg

st.set_page_config(page_title="SonrIA · Seguimiento oral", page_icon="🦷", layout="wide")

def _leer_pin():
    try:
        return str(st.secrets["ODONTO_PIN"])          # en Streamlit Cloud: Settings -> Secrets
    except Exception:
        return os.environ.get("ODONTO_PIN", "1234")   # en local: PIN de demo


PIN_ODONTOLOGO = _leer_pin()
SINTOMAS = ["Dolor", "Sangrado de encías", "Sensibilidad al frío/calor", "Herida o llaga que no sana",
            "Mal aliento persistente", "Hinchazón"]
CONDUCTAS = ["Cita presencial prioritaria (esta semana)", "Cita presencial programada",
             "Seguimiento remoto: nueva foto en 1 mes", "Seguimiento remoto: nueva foto en 3 meses",
             "Repetir la foto (no se ve bien)", "Sin hallazgos: control de rutina"]


# ------------------------------------------------------------------ utilidades
def leer_imagen(archivo):
    datos = np.frombuffer(archivo.getvalue(), np.uint8)
    return cv2.imdecode(datos, cv2.IMREAD_COLOR)


def rgb(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def chip(nivel):
    return (f"<span style='background:{pl.COLOR_NIVEL[nivel]};color:#fff;padding:3px 10px;"
            f"border-radius:12px;font-weight:600;font-size:0.9em'>{nivel}</span>")


def fecha_corta(iso):
    return datetime.fromisoformat(iso).strftime("%d/%m/%Y %H:%M")


def b64(ruta, ancho=520):
    img = cv2.imread(str(ruta))
    h, w = img.shape[:2]
    img = cv2.resize(img, (ancho, int(h * ancho / w)))
    return base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()


def reporte_html(v):
    rev = v["revision_json"] or {}
    hall = "".join(
        f"<tr><td>{i}</td><td>{h['etiqueta']}</td><td>{h['conf']:.2f}</td><td>{h['area_pct']:.2f}%</td>"
        f"<td>{h['severidad']}</td><td>{rev.get('dictamen', {}).get(str(i), '—')}</td></tr>"
        for i, h in enumerate(v["hallazgos_json"], 1)) or "<tr><td colspan=6>Sin hallazgos</td></tr>"
    motivos = "".join(f"<li>{m}</li>" for m in v["motivos"])
    return f"""<html><head><meta charset='utf-8'><title>Reporte {v['paciente_id']}</title>
<style>body{{font-family:Arial,sans-serif;margin:28px;color:#1d2b33}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ccc;padding:6px;text-align:left}}th{{background:#12313b;color:#fff}}
.n{{display:inline-block;padding:4px 12px;border-radius:12px;color:#fff;background:{pl.COLOR_NIVEL[v['nivel']]}}}</style></head><body>
<h2>Reporte de seguimiento oral</h2>
<p><b>Paciente:</b> {v['paciente_nombre'] or ''} ({v['paciente_id']}) · <b>Fecha de la foto:</b> {fecha_corta(v['fecha'])}</p>
<p><b>Prioridad asignada por el sistema:</b> <span class='n'>{v['nivel']}</span> · {v['accion']}</p>
<ul>{motivos}</ul>
<p><b>Síntomas reportados:</b> {', '.join(v['sintomas']) or 'ninguno'}. {v['nota_paciente'] or ''}</p>
<img src='data:image/jpeg;base64,{b64(reg.ruta_foto(v['foto_anotada']))}' width='520'>
<h3>Detecciones del modelo y dictamen del odontólogo</h3>
<table><tr><th>#</th><th>Hallazgo</th><th>Confianza</th><th>Área</th><th>Severidad</th><th>Dictamen</th></tr>{hall}</table>
<h3>Conclusión del odontólogo</h3>
<p><b>Conducta:</b> {rev.get('conducta', 'pendiente de revisión')}</p>
<p>{rev.get('conclusion', '')}</p>
<p style='color:#777;font-size:0.85em'>Las detecciones son una herramienta de apoyo generada por un modelo de visión
computacional (YOLOv8). No constituyen un diagnóstico: la conclusión clínica es del odontólogo.</p></body></html>"""


# ------------------------------------------------------------------ vista PACIENTE
def vista_paciente():
    st.title("🦷 Envía una foto de tu boca")
    st.caption("Tu odontólogo la revisará con ayuda de un modelo de inteligencia artificial.")

    tab_enviar, tab_mis = st.tabs(["📸 Nueva foto", "📬 Mis envíos"])
    with tab_enviar:
        c1, c2 = st.columns(2)
        pid = c1.text_input("Documento de identidad", key="pid").strip()
        nombre = c2.text_input("Nombre", key="nombre").strip()
        sintomas = st.multiselect("¿Tienes alguna molestia? (opcional)", SINTOMAS, placeholder="Elige una o varias")
        nota = st.text_area("Comentario para tu odontólogo (opcional)", height=80)

        with st.expander("💡 Cómo tomar una buena foto", expanded=False):
            st.markdown("- Busca **buena luz** (luz natural o la linterna de otro celular).\n"
                        "- Abre bien la boca y separa los labios.\n"
                        "- Acerca la cámara a **10–15 cm** y espera a que enfoque.\n"
                        "- Una foto por zona: dientes de frente, arriba o abajo.")

        modo = st.radio("Foto", ["Subir una foto", "Tomar con la cámara"], horizontal=True, label_visibility="collapsed")
        archivo = (st.file_uploader("Foto de la boca", type=["jpg", "jpeg", "png", "webp"])
                   if modo == "Subir una foto" else st.camera_input("Foto de la boca"))
        if archivo is not None:
            st.image(archivo, width=360)

        if st.button("Enviar a mi odontólogo", type="primary", disabled=not (pid and archivo)):
            img = leer_imagen(archivo)
            if img is None:
                st.error("No se pudo leer la imagen. Prueba con otra foto (JPG o PNG).")
                return
            with st.spinner("Revisando la foto..."):
                res = pl.analizar(img, reg.ultima_valida(pid))
            if not res["calidad"]["ok"]:
                st.warning("**Necesitamos otra foto:** " + ", ".join(res["calidad"]["problemas"])
                           + ". Revisa los consejos de arriba y vuelve a intentarlo. Esta foto no se envió.")
                return
            reg.guardar_visita(pid, nombre, sintomas, nota, img, res)
            st.success("✅ **Foto enviada.** Tu odontólogo la revisará y verás su respuesta en «Mis envíos».")
            st.info("Si tienes dolor fuerte, sangrado que no para o hinchazón, no esperes: pide una cita.")
        elif not pid:
            st.caption("Escribe tu documento y agrega una foto para poder enviar.")

    with tab_mis:
        pid2 = st.text_input("Documento de identidad", key="pid_consulta").strip()
        if pid2:
            vs = reg.visitas(pid2)
            if not vs:
                st.info("Todavía no hay envíos con ese documento.")
            for v in reversed(vs):
                with st.container(border=True):
                    a, b = st.columns([1, 3])
                    a.image(rgb(cv2.imread(str(reg.ruta_foto(v["foto"])))), width="stretch")
                    b.markdown(f"**Foto del {fecha_corta(v['fecha'])}**")
                    if v["estado"] == "revisado":
                        rev = v["revision_json"]
                        b.markdown(f"✅ Revisada por tu odontólogo el {fecha_corta(v['fecha_revision'])}")
                        b.markdown(f"**Indicación:** {rev['conducta']}")
                        if rev.get("mensaje_paciente"):
                            b.markdown(f"**Mensaje:** {rev['mensaje_paciente']}")
                    else:
                        b.markdown("⏳ Pendiente de revisión")


# ------------------------------------------------------------------ vista ODONTÓLOGO
def vista_odontologo():
    if not st.session_state.get("odonto_ok"):
        st.title("🔒 Acceso odontólogo")
        pin = st.text_input("PIN", type="password")
        if st.button("Entrar", type="primary"):
            if pin == PIN_ODONTOLOGO:
                st.session_state.odonto_ok = True
                st.rerun()
            st.error("PIN incorrecto")
        if PIN_ODONTOLOGO == "1234":
            st.caption("Demo local: el PIN es 1234 (se cambia con el secreto ODONTO_PIN).")
        return

    st.title("🩺 Bandeja del odontólogo")
    vs = reg.visitas()
    if not vs:
        st.info("Aún no hay fotos enviadas. Entra como paciente y envía una, o carga fotos de ejemplo.")
        if st.button("Cargar 5 fotos de ejemplo"):
            with st.spinner("Analizando fotos de ejemplo..."):
                cargar_demo.cargar()
            st.rerun()
        return

    pend = [v for v in vs if v["estado"] == "pendiente"]
    m = st.columns(4)
    m[0].metric("Pendientes", len(pend))
    m[1].metric("🔴 Rojas pendientes", sum(v["nivel"] == "ROJO" for v in pend))
    m[2].metric("🟡 Amarillas pendientes", sum(v["nivel"] == "AMARILLO" for v in pend))
    m[3].metric("Pacientes", len({v["paciente_id"] for v in vs}))

    filtro = st.segmented_control("Mostrar", ["Pendientes", "Revisadas", "Todas"], default="Pendientes")
    lista = {"Pendientes": pend, "Revisadas": [v for v in vs if v["estado"] == "revisado"], "Todas": vs}[filtro or "Pendientes"]
    lista = sorted(lista, key=lambda v: (v["estado"] != "pendiente", pl.PRIORIDAD_NIVEL[v["nivel"]], v["fecha"]))
    if not lista:
        st.success("No hay visitas en esta lista.")
        return

    tabla = pd.DataFrame([{
        "id": v["id"], "Prioridad": v["nivel"], "Paciente": f"{v['paciente_nombre'] or ''} ({v['paciente_id']})",
        "Fecha": fecha_corta(v["fecha"]), "Hallazgos": v["n_hallazgos"],
        "Síntomas": ", ".join(v["sintomas"]) or "—", "Estado": v["estado"]} for v in lista])
    sel = st.dataframe(tabla.set_index("id"), width="stretch", on_select="rerun", selection_mode="single-row",
                       hide_index=True)
    filas = sel.selection.rows
    v = reg.visita(int(tabla.iloc[filas[0] if filas else 0]["id"]))
    st.divider()
    detalle_visita(v)


def detalle_visita(v):
    st.markdown(f"### {v['paciente_nombre'] or 'Paciente'} · {v['paciente_id']} &nbsp; {chip(v['nivel'])}",
                unsafe_allow_html=True)
    st.caption(f"Foto del {fecha_corta(v['fecha'])} · Sugerencia del sistema: {v['accion']}")

    izq, der = st.columns([3, 2])
    with izq:
        ver = st.segmented_control("Imagen", ["Con detecciones", "Original"], default="Con detecciones",
                                   key=f"ver_{v['id']}")
        nombre = v["foto"] if ver == "Original" else v["foto_anotada"]
        st.image(rgb(cv2.imread(str(reg.ruta_foto(nombre)))), width="stretch")
        st.caption("Rojo = severidad alta · Naranja = severidad media. El número de cada caja corresponde a la tabla.")
    with der:
        st.markdown("**Por qué esta prioridad**")
        for mtv in v["motivos"]:
            st.markdown(f"- {mtv}")
        st.markdown(f"**Síntomas del paciente:** {', '.join(v['sintomas']) or 'ninguno'}")
        if v["nota_paciente"]:
            st.markdown(f"**Comentario:** {v['nota_paciente']}")
        if v["hallazgos_json"]:
            st.markdown("**Detecciones del modelo**")
            st.dataframe(pd.DataFrame([{"#": i, "Hallazgo": h["etiqueta"], "Conf.": h["conf"],
                                        "Área %": round(h["area_pct"], 1)}
                                       for i, h in enumerate(v["hallazgos_json"], 1)]),
                         hide_index=True, width="stretch")
        else:
            st.markdown("El modelo **no detectó** hallazgos. Revisa la foto igualmente: puede haber omisiones.")

    historial(v)
    formulario_revision(v)


def historial(v):
    hist = reg.visitas(v["paciente_id"])
    if len(hist) < 2:
        return
    with st.expander(f"📈 Historial del paciente ({len(hist)} fotos)", expanded=True):
        df = pd.DataFrame([{"Fecha": datetime.fromisoformat(h["fecha"]), "Área de riesgo (%)": h["area_riesgo_pct"]}
                           for h in hist if h["calidad_ok"]])
        st.line_chart(df.set_index("Fecha"), height=200)
        cols = st.columns(min(len(hist), 5))
        for c, h in zip(cols, hist[-5:]):
            c.image(rgb(cv2.imread(str(reg.ruta_foto(h["foto_anotada"])))), width="stretch")
            c.markdown(f"{fecha_corta(h['fecha'])}<br>{chip(h['nivel'])}", unsafe_allow_html=True)


def formulario_revision(v):
    rev = v["revision_json"] or {}
    st.markdown("### ✍️ Tu conclusión")
    with st.form(f"rev_{v['id']}"):
        dictamen = {}
        for i, h in enumerate(v["hallazgos_json"], 1):
            previo = rev.get("dictamen", {}).get(str(i), "Sin definir")
            opciones = ["Confirmo", "Descarto (falso positivo)", "Sin definir"]
            dictamen[str(i)] = st.radio(f"{i}. {h['etiqueta']} (confianza {h['conf']:.2f})", opciones,
                                        index=opciones.index(previo), horizontal=True)
        omitidos = st.multiselect("Hallazgos que el modelo NO marcó",
                                  [e for _, e in pl.POLITICA.values()] + ["Otro"], default=rev.get("omitidos", []),
                                  placeholder="Ninguno")
        conducta = st.selectbox("Conducta", CONDUCTAS,
                                index=CONDUCTAS.index(rev["conducta"]) if rev.get("conducta") in CONDUCTAS else 0)
        conclusion = st.text_area("Conclusión clínica (solo la ves tú)", value=rev.get("conclusion", ""))
        mensaje = st.text_area("Mensaje para el paciente", value=rev.get("mensaje_paciente", ""))
        if st.form_submit_button("Guardar revisión", type="primary"):
            reg.guardar_revision(v["id"], dict(dictamen=dictamen, omitidos=omitidos, conducta=conducta,
                                              conclusion=conclusion, mensaje_paciente=mensaje))
            st.success("Revisión guardada. El paciente ya puede ver la indicación.")
            st.rerun()

    st.download_button("⬇️ Descargar reporte (HTML)", reporte_html(reg.visita(v["id"])),
                       file_name=f"reporte_{v['paciente_id']}_{v['id']}.html", mime="text/html")


# ------------------------------------------------------------------ navegación
with st.sidebar:
    st.markdown("## 🦷 SonrIA")
    rol = st.radio("Entrar como", ["Paciente", "Odontólogo"])
    st.divider()
    st.caption("Modelo: YOLOv8s (ONNX) · 5 clases: caries, úlcera, lesión sospechosa, gingivitis y sarro.")
    st.caption("Herramienta de apoyo, **no** un diagnóstico.")
    if rol == "Odontólogo" and st.session_state.get("odonto_ok") and st.button("Salir"):
        st.session_state.odonto_ok = False
        st.rerun()

if rol == "Paciente":
    vista_paciente()
else:
    vista_odontologo()
