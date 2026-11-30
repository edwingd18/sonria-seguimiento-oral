# SonrIA · App de seguimiento oral remoto

El paciente envía una foto de su boca → la app revisa la calidad → el modelo YOLOv8 (ONNX) detecta
caries, úlceras, lesiones sospechosas, gingivitis y sarro → la foto llega a la bandeja del odontólogo
ordenada por prioridad (ROJO / AMARILLO / VERDE) → el odontólogo confirma o descarta cada detección,
escribe su conclusión y la conducta → el paciente ve la indicación en «Mis envíos».

## Correr en tu computador

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r app/requirements.txt
.venv/bin/streamlit run app/app.py
```

Se abre en http://localhost:8501. PIN del odontólogo para la demo: `1234` (variable `ODONTO_PIN`).
Fotos de ejemplo: copia fotos **originales** (sin cajas dibujadas) del dataset en `app/ejemplos/` y usa el botón
«Cargar fotos de ejemplo» de la bandeja vacía, o `.venv/bin/python app/cargar_demo.py`.

## Archivos

| Archivo | Qué hace |
|---|---|
| `pipeline.py` | Calidad de la foto, detección con el modelo ONNX, severidad, nivel de alerta (misma lógica del notebook, secciones 8–9) |
| `registro.py` | Base de datos SQLite de visitas y revisiones (`datos/seguimiento.db`) |
| `app.py` | Pantallas de paciente y odontólogo (Streamlit) |
| `modelo/dental_yolov8_best.onnx` | Mejor modelo del notebook (E2 · YOLOv8s) |

Herramienta de apoyo: **no** es un diagnóstico. Las fotos son datos de salud; esta versión es una demo
académica (sin cifrado ni usuarios reales).
