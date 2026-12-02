# SonrIA · Detección de alteraciones bucales para el seguimiento remoto de pacientes

Proyecto final de **Visión Computacional con Deep Learning** (UAO · 2026-2).
Integrantes: Juan Camilo Henao Espinosa · Edwin Andrés Guerrero Diaz

## Demo
 [![Demo de SonrIA](https://img.youtube.com/vi/sbRgd3dT4cY/0.jpg)](https://youtu.be/sbRgd3dT4cY)


## Qué hace

1. El **paciente** toma o sube una foto de su boca.
2. La app revisa la **calidad** de la foto (nitidez, brillo, resolución). Si no sirve, pide otra.
3. Un modelo **YOLOv8s** detecta 5 tipos de hallazgo: caries, úlcera, lesión sospechosa (cancer), gingivitis y sarro.
4. Las detecciones se convierten en una **prioridad** (ROJO / AMARILLO / VERDE) y se comparan con la foto anterior del mismo paciente.
5. El **odontólogo** ve su bandeja ordenada por prioridad, confirma o descarta cada detección, escribe su conclusión y la conducta.
6. El paciente ve la indicación del odontólogo en «Mis envíos».

> Herramienta de apoyo, **no** un diagnóstico. La conclusión clínica es siempre del odontólogo.

## Contenido del repositorio

| Ruta | Qué es |
|---|---|
| `Proyecto_Final_Vision_Computacional_Salud_Oral_(2).ipynb` | Notebook con las 6 fases: datos, preparación, selección de modelos, entrenamiento, evaluación e interpretación |
| `app/` | Aplicación web (Streamlit) que usa el modelo entrenado |
| `app/modelo/dental_yolov8_best.onnx` | Mejor modelo (E2 · YOLOv8s) exportado a ONNX |
| `entregables/` | Pesos `.pt`, diagrama del pipeline, tabla de experimentos y reporte de ejemplo |

## Resultados de los experimentos (validación)

| Experimento | Parámetros (M) | Precisión | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| E1 · YOLOv8n preentrenado | 3.14 | 0.534 | 0.581 | 0.564 | 0.267 |
| **E2 · YOLOv8s preentrenado** | 11.14 | 0.566 | 0.603 | 0.576 | **0.271** |
| E3 · YOLOv8n desde cero | 3.01 | 0.509 | 0.541 | 0.513 | 0.231 |

## Correr la app en tu computador

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r app/requirements.txt
.venv/bin/streamlit run app/app.py
```

PIN del odontólogo en local: `1234`. En la nube se define con el secreto `ODONTO_PIN`.

## Tecnologías

- **Entrenamiento:** Google Colab (GPU T4), PyTorch, Ultralytics YOLOv8, dataset *Multi-Class Oral Disease Detection* (Kaggle).
- **App:** Python 3.12, Streamlit, ONNX Runtime, OpenCV, NumPy, pandas, SQLite.
- **Despliegue:** Streamlit Community Cloud.

## Limitaciones

- Dataset público, no validado clínicamente; métricas moderadas (mAP50 ≈ 0.58).
- En la nube gratuita las fotos y revisiones se borran cuando la app se reinicia.
- Demo académica: sin cifrado ni cuentas reales de usuario. Las fotos de la boca son datos de salud.
