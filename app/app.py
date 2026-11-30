"""SonrIA · Seguimiento oral remoto.

Paciente: se identifica, toma o sube una foto de su boca -> la app revisa la calidad -> el modelo YOLOv8
la analiza -> la visita llega a la bandeja del odontólogo con una prioridad.
Odontólogo: abre las visitas por prioridad, revisa cada detección (con su recorte ampliado), decide la
conducta y envía la respuesta. El paciente la ve en «Mis respuestas».

Ejecutar:  streamlit run app/app.py
"""
from __future__ import annotations

import base64
import os
from datetime import datetime

import cv2
import pandas as pd
import numpy as np
import streamlit as st

import cargar_demo
import pipeline as pl
import registro as reg

st.set_page_config(page_title="SonrIA · Seguimiento oral", page_icon=":material/dentistry:", layout="wide")

SINTOMAS = ["Dolor", "Sangrado de encías", "Sensibilidad", "Llaga que no sana", "Mal aliento", "Hinchazón"]
CONDUCTAS = ["Cita presencial prioritaria (esta semana)", "Cita presencial programada",
             "Seguimiento remoto: nueva foto en 1 mes", "Seguimiento remoto: nueva foto en 3 meses",
             "Repetir la foto (no se ve bien)", "Sin hallazgos: control de rutina"]
DICTAMEN = ["Confirmo", "Descarto", "Dudoso"]
NIVEL_UI = {  # color de Streamlit, ícono, nombre corto
    "ROJO": ("red", ":material/priority_high:", "Prioritario"),
    "AMARILLO": ("orange", ":material/visibility:", "Revisar"),
    "VERDE": ("green", ":material/check_circle:", "Rutina"),
    "REPETIR FOTO": ("gray", ":material/photo_camera:", "Repetir foto"),
}
CONSEJOS = {
    "la foto está borrosa": "Apoya los codos, espera a que la cámara enfoque y no te muevas al tomarla.",
    "la foto está muy oscura": "Busca luz natural o pide a alguien que ilumine con la linterna de otro celular.",
    "la foto tiene demasiada luz": "Apaga el flash y aléjate un poco de la ventana o de la lámpara.",
    "la foto tiene muy poca resolución": "Usa la cámara principal del celular, sin zoom digital ni capturas de pantalla.",
}


def _leer_pin():
    try:
        return str(st.secrets["ODONTO_PIN"])          # Streamlit Cloud: Settings -> Secrets
    except Exception:
        return os.environ.get("ODONTO_PIN", "1234")   # local: PIN de demo


PIN_ODONTOLOGO = _leer_pin()


# ------------------------------------------------------------------ utilidades
def rgb(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def foto(nombre):
    return cv2.imread(str(reg.ruta_foto(nombre)))


def insignia(nivel):
    color, icono, corto = NIVEL_UI[nivel]
    return f":{color}-badge[{icono} {corto}]"


def fecha_corta(iso):
    return datetime.fromisoformat(iso).strftime("%d/%m/%Y %H:%M")


def hace(iso):
    seg = (datetime.now() - datetime.fromisoformat(iso)).total_seconds()
    if seg < 3600:
        return f"hace {max(1, int(seg // 60))} min"
    if seg < 86400:
        return f"hace {int(seg // 3600)} h"
    return f"hace {int(seg // 86400)} d"


def recorte(img_bgr, bbox, margen=0.6, minimo=90):
    """Zona ampliada alrededor de una detección, para que el odontólogo la vea de cerca."""
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    lado = max(x2 - x1, y2 - y1) * (1 + margen)
    lado = max(lado, minimo)
    a, b = int(max(0, cx - lado / 2)), int(max(0, cy - lado / 2))
    c, d = int(min(W, cx + lado / 2)), int(min(H, cy + lado / 2))
    return rgb(img_bgr[b:d, a:c])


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
    omitidos = ", ".join(rev.get("omitidos", [])) or "ninguno"
    return f"""<html><head><meta charset='utf-8'><title>Reporte {v['paciente_id']}</title>
<style>body{{font-family:Arial,sans-serif;margin:28px;color:#1d2b33;max-width:820px}}table{{border-collapse:collapse;width:100%}}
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
<p><b>Hallazgos que el modelo no marcó:</b> {omitidos}</p>
<h3>Conclusión del odontólogo</h3>
<p><b>Conducta:</b> {rev.get('conducta', 'pendiente de revisión')}</p>
<p>{rev.get('conclusion', '')}</p>
<p style='color:#777;font-size:0.85em'>Las detecciones son una herramienta de apoyo generada por un modelo de visión
computacional (YOLOv8). No constituyen un diagnóstico: la conclusión clínica es del odontólogo.</p></body></html>"""


def pie():
    st.divider()
    st.caption("SonrIA usa un modelo YOLOv8 entrenado para detectar caries, úlceras, lesiones sospechosas, "
               "gingivitis y sarro. Es una herramienta de apoyo: la conclusión clínica es siempre del odontólogo.")


# ================================================================== PACIENTE
def pagina_paciente():
    pac = st.session_state.get("paciente")
    if not pac:
        identificar_paciente()
        pie()
        return

    c1, c2 = st.columns([4, 1], vertical_alignment="center")
    c1.title(f"Hola, {pac['nombre'].split()[0] if pac['nombre'] else 'paciente'}")
    if c2.button("No soy yo", icon=":material/logout:", type="tertiary"):
        st.session_state.pop("paciente")
        st.session_state.pop("enviado", None)
        st.rerun()

    mias = reg.visitas(pac["id"])
    nuevas = sum(v["estado"] == "revisado" for v in mias)
    tab_foto, tab_resp = st.tabs([":material/add_a_photo: Enviar una foto",
                                  f":material/forum: Mis respuestas ({nuevas})"])
    with tab_foto:
        enviar_foto(pac)
    with tab_resp:
        mis_respuestas(mias)
    pie()


def identificar_paciente():
    st.title("Envía una foto de tu boca a tu odontólogo")
    st.write("Tu odontólogo la revisa con ayuda de un modelo de inteligencia artificial y te responde por aquí.")
    with st.form("identidad", border=True):
        st.subheader("¿Quién eres?")
        c1, c2 = st.columns(2)
        pid = c1.text_input("Documento de identidad", placeholder="Ej. 1001234567")
        nombre = c2.text_input("Nombre completo", placeholder="Ej. Ana Torres")
        if st.form_submit_button("Continuar", type="primary", icon=":material/arrow_forward:"):
            if not pid.strip():
                st.error("Escribe tu documento para que tu odontólogo sepa de quién es la foto.")
            else:
                st.session_state.paciente = {"id": pid.strip(), "nombre": nombre.strip()}
                st.rerun()


def enviar_foto(pac):
    if st.session_state.get("enviado"):
        with st.container(border=True):
            st.subheader(":material/task_alt: Foto enviada")
            st.write("Tu odontólogo la revisará y verás su respuesta en **Mis respuestas**.")
            st.write("Si tienes dolor fuerte, sangrado que no para o hinchazón, no esperes la respuesta: pide una cita.")
            if st.button("Enviar otra foto", icon=":material/add_a_photo:"):
                st.session_state.enviado = False
                st.session_state.n_foto = st.session_state.get("n_foto", 0) + 1
                st.rerun()
        return

    n = st.session_state.get("n_foto", 0)
    consejos, izq = st.columns([1, 2], gap="large")   # en celular, los consejos quedan antes de la foto
    with consejos, st.container(border=True):
        st.markdown("**:material/lightbulb: Para una buena foto**")
        st.markdown("- Busca **buena luz**: natural, o la linterna de otro celular.\n"
                    "- Abre bien la boca y separa los labios con los dedos.\n"
                    "- Acerca la cámara a **10–15 cm** y espera a que enfoque.\n"
                    "- Una foto por zona: de frente, arriba o abajo.")
    with izq:
        modo = st.segmented_control("Foto", ["Subir archivo", "Tomar con la cámara"], default="Subir archivo",
                                    key=f"modo_{n}", label_visibility="collapsed")
        if modo == "Tomar con la cámara":
            archivo = st.camera_input("Toma la foto", key=f"cam_{n}")
        else:
            archivo = st.file_uploader("Elige una foto de tu boca", type=["jpg", "jpeg", "png", "webp"], key=f"up_{n}")
            if archivo is not None:
                st.image(archivo, width=420)

        st.markdown("**¿Tienes alguna molestia?**")
        cols = st.columns(2)
        sintomas = [s for k, s in enumerate(SINTOMAS) if cols[k % 2].checkbox(s, key=f"sint_{n}_{k}")]
        nota = st.text_area("Algo más que quieras contarle (opcional)", height=90, key=f"nota_{n}",
                            placeholder="Ej. Me duele al masticar del lado derecho desde hace una semana.")
        enviar = st.button("Enviar a mi odontólogo", type="primary", icon=":material/send:",
                           disabled=archivo is None)
        if archivo is None:
            st.caption("Agrega una foto para poder enviarla.")

    if enviar:
        img = cv2.imdecode(np.frombuffer(archivo.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("No pudimos abrir esa imagen. Prueba con una foto JPG o PNG.")
            return
        with st.spinner("Revisando que la foto se vea bien..."):
            res = pl.analizar(img, reg.ultima_valida(pac["id"]))
        if not res["calidad"]["ok"]:
            with st.container(border=True):
                st.subheader(":material/photo_camera: Necesitamos otra foto")
                st.write("Esta foto no se envió porque tu odontólogo no la podría revisar bien:")
                for p in res["calidad"]["problemas"]:
                    st.markdown(f"- **{p.capitalize()}.** {CONSEJOS.get(p, '')}")
            return
        reg.guardar_visita(pac["id"], pac["nombre"], sintomas, nota, img, res)
        st.session_state.enviado = True
        st.rerun()


def mis_respuestas(mias):
    if not mias:
        st.info("Aún no has enviado fotos. Cuando tu odontólogo revise una, su respuesta aparecerá aquí.",
                icon=":material/inbox:")
        return
    for v in reversed(mias):
        with st.container(border=True):
            a, b = st.columns([1, 3], gap="medium")
            a.image(rgb(foto(v["foto"])), width="stretch")
            b.markdown(f"**Foto del {fecha_corta(v['fecha'])}**")
            if v["estado"] == "revisado":
                rev = v["revision_json"]
                b.badge("Revisada por tu odontólogo", icon=":material/check:", color="green")
                b.markdown(f"**Indicación:** {rev['conducta']}")
                if rev.get("mensaje_paciente"):
                    b.markdown(f"**Mensaje:** {rev['mensaje_paciente']}")
            else:
                b.badge("Esperando revisión", icon=":material/schedule:", color="gray")


# ================================================================== ODONTÓLOGO
def pagina_odontologo():
    if not st.session_state.get("odonto_ok"):
        _, centro, _ = st.columns([1, 2, 1])
        with centro, st.form("acceso", border=True):
            st.subheader(":material/lock: Acceso odontólogo")
            pin = st.text_input("PIN", type="password")
            if st.form_submit_button("Entrar", type="primary", width="stretch"):
                if pin == PIN_ODONTOLOGO:
                    st.session_state.odonto_ok = True
                    st.rerun()
                st.error("PIN incorrecto. Inténtalo de nuevo.")
            if PIN_ODONTOLOGO == "1234":
                st.caption("Demo local: el PIN es 1234.")
        return

    vs = reg.visitas()
    if not vs:
        bandeja_vacia()
        return

    pend = [v for v in vs if v["estado"] == "pendiente"]
    grupos = {"pend": pend, "rev": [v for v in vs if v["estado"] == "revisado"]}
    nombres = {"pend": "Pendientes", "rev": "Revisadas"}

    lista_col, detalle_col = st.columns([1, 2.4], gap="large")
    with lista_col:
        t, s = st.columns([2, 1], vertical_alignment="center")
        t.subheader("Bandeja")
        if s.button("Salir", icon=":material/logout:", type="tertiary"):
            st.session_state.odonto_ok = False
            st.rerun()
        filtro = st.segmented_control("Mostrar", list(grupos), default="pend", key="filtro",
                                      format_func=lambda k: f"{nombres[k]} · {len(grupos[k])}",
                                      label_visibility="collapsed") or "pend"
        lista = sorted(grupos[filtro], key=lambda v: (v["estado"] != "pendiente",
                                                      pl.PRIORIDAD_NIVEL[v["nivel"]], v["fecha"]))
        if not lista:
            st.success("Nada pendiente. Todas las fotos están revisadas.", icon=":material/done_all:")
            return
        ids = [v["id"] for v in lista]
        if st.session_state.get("sel") not in ids:
            st.session_state.sel = ids[0]
        for v in lista:
            color, icono, corto = NIVEL_UI[v["nivel"]]
            nombre = v["paciente_nombre"] or v["paciente_id"]
            activo = v["id"] == st.session_state.sel
            detalle = f"{v['n_hallazgos']} hallazgo{'s' if v['n_hallazgos'] != 1 else ''} · {hace(v['fecha'])}"
            etiqueta = (f"{icono} **{nombre}**  \n{detalle}" if activo
                        else f":{color}[{icono}] **{nombre}**  \n:gray[{detalle}]")
            if st.button(etiqueta, key=f"item_{v['id']}", width="stretch", type="primary" if activo else "secondary"):
                st.session_state.sel = v["id"]
                st.rerun()

    with detalle_col:
        detalle_visita(reg.visita(st.session_state.sel), [v["id"] for v in pend])


def bandeja_vacia():
    st.subheader("Bandeja")
    with st.container(border=True):
        st.markdown("### :material/inbox: Todavía no hay fotos")
        st.write("Cuando un paciente envíe una foto, aparecerá aquí ordenada por prioridad: "
                 "primero las rojas, luego las amarillas y al final las verdes.")
        st.write("Para probar: entra como **Paciente** (arriba) y envía una foto.")
        if cargar_demo.fotos() and st.button(f"Cargar {len(cargar_demo.fotos())} fotos de ejemplo",
                                             icon=":material/science:"):
            with st.spinner("Analizando fotos de ejemplo..."):
                cargar_demo.cargar()
            st.rerun()


def detalle_visita(v, pendientes):
    st.markdown(f"## {v['paciente_nombre'] or 'Paciente'} &nbsp;{insignia(v['nivel'])}")
    st.caption(f"Documento {v['paciente_id']} · foto del {fecha_corta(v['fecha'])} · "
               f"síntomas: {', '.join(v['sintomas']) or 'ninguno'}")
    if v["nota_paciente"]:
        st.markdown(f"> {v['nota_paciente']}")

    hist = reg.visitas(v["paciente_id"])
    t_foto, t_hist = st.tabs([":material/image_search: Foto y hallazgos",
                              f":material/timeline: Historial ({len(hist)})"])
    with t_foto:
        izq, der = st.columns([3, 2], gap="medium")
        with izq:
            ver = st.segmented_control("Imagen", ["Con detecciones", "Original"], default="Con detecciones",
                                       key=f"ver_{v['id']}", label_visibility="collapsed") or "Con detecciones"
            st.image(rgb(foto(v["foto"] if ver == "Original" else v["foto_anotada"])), width="stretch")
        with der:
            st.markdown("**Por qué esta prioridad**")
            for m in v["motivos"]:
                st.markdown(f"- {m}")
            st.markdown(f"**Sugerencia del sistema:** {v['accion']}")
    with t_hist:
        historial(hist)

    revisar(v, pendientes)


def historial(hist):
    validas = [h for h in hist if h["calidad_ok"]]
    if len(validas) < 2:
        st.info("Es la primera foto de este paciente. Con la próxima podrás comparar cómo evoluciona.",
                icon=":material/timeline:")
    else:
        df = pd.DataFrame([{"Fecha": datetime.fromisoformat(h["fecha"]),
                            "Área con hallazgos (% de la foto)": h["area_riesgo_pct"]} for h in validas])
        st.line_chart(df.set_index("Fecha"), height=200)
    cols = st.columns(4)
    for c, h in zip(cols * (len(hist) // 4 + 1), reversed(hist)):
        c.image(rgb(foto(h["foto_anotada"])), width="stretch")
        c.markdown(f"{insignia(h['nivel'])}  \n:gray[{fecha_corta(h['fecha'])}]")


def revisar(v, pendientes):
    rev = v["revision_json"] or {}
    vid = v["id"]
    st.markdown("### Tu revisión")
    if v["estado"] == "revisado":
        st.caption(f"Revisada el {fecha_corta(v['fecha_revision'])}. Puedes corregirla y volver a enviarla.")

    img = foto(v["foto"])
    if v["hallazgos_json"]:
        st.caption("Mira cada zona que marcó el modelo y dinos si estás de acuerdo.")
        for i, h in enumerate(v["hallazgos_json"], 1):
            with st.container(border=True):
                a, b = st.columns([1, 3], gap="medium", vertical_alignment="center")
                a.image(recorte(img, h["bbox"]), width="stretch")
                color = "red" if h["severidad"] == "alta" else "orange"
                b.markdown(f"**{i}. {h['etiqueta']}**  \n:{color}[Severidad {h['severidad']}] · "
                           f"confianza del modelo {h['conf']:.0%} · ocupa {h['area_pct']:.1f}% de la foto")
                b.segmented_control("Tu dictamen", DICTAMEN, key=f"dict_{vid}_{i}",
                                    default=rev.get("dictamen", {}).get(str(i)) if rev.get("dictamen", {}).get(str(i)) in DICTAMEN else None,
                                    label_visibility="collapsed")
    else:
        st.info("El modelo no marcó ninguna zona. Revisa la foto igualmente: puede haber omisiones.",
                icon=":material/search_off:")

    st.multiselect("¿Ves algo que el modelo no marcó?", [e for _, e in pl.POLITICA.values()] + ["Otro"],
                   default=rev.get("omitidos", []), key=f"omit_{vid}", placeholder="Nada adicional")
    sugerida = {"ROJO": 0, "AMARILLO": 2, "VERDE": 5, "REPETIR FOTO": 4}[v["nivel"]]
    st.selectbox("Conducta", CONDUCTAS, key=f"cond_{vid}",
                 index=CONDUCTAS.index(rev["conducta"]) if rev.get("conducta") in CONDUCTAS else sugerida)
    c1, c2 = st.columns(2)
    c1.text_area("Nota clínica (solo la ves tú)", value=rev.get("conclusion", ""), key=f"concl_{vid}", height=110)
    c2.text_area("Mensaje para el paciente", value=rev.get("mensaje_paciente", ""), key=f"msg_{vid}", height=110,
                 placeholder="Ej. Te espero esta semana para revisar la zona marcada.")

    b1, b2 = st.columns([1, 1])
    if b1.button("Enviar respuesta al paciente", type="primary", icon=":material/send:", width="stretch"):
        confirmar_respuesta(v, pendientes)
    b2.download_button("Descargar reporte", reporte_html(v), file_name=f"reporte_{v['paciente_id']}_{vid}.html",
                       mime="text/html", icon=":material/download:", width="stretch")


@st.dialog("Enviar respuesta al paciente")
def confirmar_respuesta(v, pendientes):
    vid = v["id"]
    s = st.session_state
    dictamen = {str(i): s.get(f"dict_{vid}_{i}") or "Sin definir" for i in range(1, len(v["hallazgos_json"]) + 1)}
    sin_definir = sum(d == "Sin definir" for d in dictamen.values())
    nombre = v["paciente_nombre"] or v["paciente_id"]

    st.markdown(f"**{nombre}** verá esta indicación:")
    st.markdown(f"> **{s[f'cond_{vid}']}**" + (f"  \n> {s[f'msg_{vid}']}" if s[f"msg_{vid}"] else ""))
    if dictamen:
        conteo = {d: sum(x == d for x in dictamen.values()) for d in DICTAMEN + ["Sin definir"]}
        st.markdown("Tu dictamen sobre las detecciones: " +
                    " · ".join(f"{k.lower()}: **{n}**" for k, n in conteo.items() if n))
    if sin_definir:
        st.warning(f"Te faltan {sin_definir} detección(es) por dictaminar. Puedes enviar igual o volver.",
                   icon=":material/info:")
    c1, c2 = st.columns(2)
    if c1.button("Volver", width="stretch"):
        st.rerun()
    if c2.button("Enviar", type="primary", icon=":material/send:", width="stretch"):
        reg.guardar_revision(vid, dict(dictamen=dictamen, omitidos=s[f"omit_{vid}"], conducta=s[f"cond_{vid}"],
                                       conclusion=s[f"concl_{vid}"], mensaje_paciente=s[f"msg_{vid}"]))
        siguientes = [p for p in pendientes if p != vid]
        if siguientes:
            s.sel = siguientes[0]
        st.toast(f"Respuesta enviada a {nombre}", icon=":material/task_alt:")
        st.rerun()


# ================================================================== navegación
paginas = [st.Page(pagina_paciente, title="Paciente", icon=":material/person:", url_path="paciente", default=True),
           st.Page(pagina_odontologo, title="Odontólogo", icon=":material/stethoscope:", url_path="odontologo")]
st.navigation(paginas, position="top").run()
