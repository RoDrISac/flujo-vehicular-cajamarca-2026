# 🚦 Sistema predictivo de flujo vehicular — Cajamarca 2026

Aplicación web y cuaderno de Machine Learning (XGBoost) que estiman el **volumen vehicular cada 15 minutos** en tres
corredores de Cajamarca, como apoyo a la gestión del tránsito. Proyecto final del curso Sistemas Inteligentes y
Machine Learning (UPN, 2026-2), Equipo 6.

App desplegada: <https://flujo-vehicular-cajamarca-2026.streamlit.app/>

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RoDrISac/flujo-vehicular-cajamarca-2026/blob/main/notebooks/Proyecto_Sistemas_Inteligentes_Cajamarca_2026.ipynb)

> **Sobre los datos.** `data/raw/aforos_cajamarca.csv` es un dataset **secundario reconstruido (semisintético)**:
> el clima coincide con la API histórica de Open-Meteo, pero los conteos tienen regularidades que no son propias de un
> aforo manual (ver la sección 2 del cuaderno). Los resultados describen el desempeño del modelo sobre ese dataset y
> no reemplazan un aforo de campo.

## Corredores

1. **Av. Hoyos Rubio** (Vía de Evitamiento Norte)
2. **Av. Atahualpa** (Vía de Evitamiento Sur)
3. **Av. Los Héroes**

## Estructura del repositorio

```text
flujo-vehicular-cajamarca-2026/
├── app.py                         # aplicación Streamlit (estimación, validación y ficha técnica)
├── requirements.txt               # dependencias de la app (Streamlit Community Cloud)
├── data/
│   ├── raw/aforos_cajamarca.csv           # dataset original: 4 212 registros, 16/05 al 11/06/2023, 07:00–19:45
│   └── processed/
│       ├── dataset_procesado.csv          # variables recalculadas sin fuga de información
│       └── predicciones_prueba.csv        # observado vs. estimado en los días de prueba
├── modelos/
│   ├── xgb_final.json                     # modelo final (formato JSON nativo de XGBoost)
│   └── metadatos.json                     # variables, umbrales, métricas y partición que lee la app
├── figuras/                               # figuras 8 a 12 del informe, generadas por el cuaderno
└── notebooks/
    ├── Proyecto_Sistemas_Inteligentes_Cajamarca_2026.ipynb  # cuaderno reproducible (CRISP-DM)
    └── requirements-notebook.txt                            # versiones con las que se ejecutó
```

## Resultados del modelo final (conjunto de prueba: 07/06 al 11/06/2023)

| Métrica | Valor | Criterio | ¿Cumple? |
|---|---|---|---|
| R² global | 0.988 | ≥ 0.85 | Sí |
| R² por corredor | Hoyos Rubio 0.967 · Atahualpa 0.898 · Los Héroes 0.806 | ≥ 0.85 en cada uno | No (Los Héroes) |
| MAPE | 2.87 % | ≤ 15 % | Sí |
| Mejora del RMSE frente a la regresión lineal | 45.4 % | ≥ 20 % | Sí |
| Brecha de generalización | 1.39 % | ≤ 10 % | Sí |
| Recall de congestión alta (P85) | 73.2 % (76.8 % con alerta calibrada) | ≥ 80 % | No |
| Tiempo de respuesta | 2.2 ms por predicción (decenas de ms en la app) | < 2 s | Sí |

El modelo final es XGBoost con **variables de calendario** (hora, día de la semana y corredor). Se eligió con el RMSE
de **validación**; en este dataset los rezagos y el clima no mejoraron el error. El conjunto de prueba se usó una sola
vez, al final.

## Ejecutar la app en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Reproducir el cuaderno

- **Google Colab:** abrir el cuaderno con el botón **Abrir en Colab** de arriba y ejecutarlo de principio a fin
  (*Entorno de ejecución → Ejecutar todas*). Si no encuentra el CSV, lo descarga de este repositorio. Colab ya trae
  TensorFlow.
- **Local:** `pip install -r notebooks/requirements-notebook.txt` y ejecutar el cuaderno desde la raíz del repositorio
  o desde `notebooks/` (unos 15 minutos en CPU).

El cuaderno vuelve a generar `data/processed/`, `modelos/` y `figuras/`. Con la semilla 42 los resultados de XGBoost
son reproducibles; los de la LSTM pueden variar ligeramente según la versión de TensorFlow.

## Despliegue (Streamlit Community Cloud)

1. Subir los cambios a la rama `main` de este repositorio (`git push`). La app se vuelve a desplegar sola con el
   nuevo `app.py`, el modelo y los metadatos.
2. Si es la primera vez: en <https://share.streamlit.io/> elegir **Create app**, este repositorio, la rama `main` y el
   archivo `app.py`.

### La app "se duerme"

Streamlit Community Cloud pone en reposo las apps que no reciben visitas durante un tiempo. Al abrirla aparece el
botón **"Yes, get this app back up!"** y tarda alrededor de un minuto en volver.

- **Antes de presentar:** abrir el enlace 5 a 10 minutos antes y, si aparece el botón, pulsarlo.
- **Opcional (no probado):** un workflow de GitHub Actions que abra la app cada 8 horas. Si se quiere usar, guardar
  el siguiente contenido como `.github/workflows/despertar-app.yml`. GitHub desactiva los workflows programados
  después de 60 días sin actividad en el repositorio.

```yaml
name: Mantener la app despierta (opcional)
on:
  schedule:
    - cron: "0 */8 * * *"
  workflow_dispatch:
jobs:
  visitar:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install playwright && python -m playwright install --with-deps chromium
      - name: Abrir la app y despertarla si está dormida
        run: |
          python - <<'EOF'
          from playwright.sync_api import sync_playwright
          URL = "https://flujo-vehicular-cajamarca-2026.streamlit.app/"
          with sync_playwright() as p:
              navegador = p.chromium.launch()
              pagina = navegador.new_page()
              pagina.goto(URL, wait_until="domcontentloaded", timeout=120000)
              boton = pagina.get_by_role("button", name="Yes, get this app back up!")
              if boton.count():
                  boton.first.click()
              pagina.wait_for_timeout(60000)
              navegador.close()
          EOF
```

## Alcance

La app estima **volumen**. No emite directivas de semaforización ni niveles de servicio HCM (el HCM define el nivel de
servicio por demoras, que este dataset no contiene). Solo estima entre las 07:00 y las 19:45, que es el rango de los
datos.

## Equipo (Grupo 6 — UPN)

- Luis Asencio
- José Muñoz
- Maria Quispe
- Rodrigo Sánchez
- Yeber Tasilla
- **Docente:** Mg. Carlos Eduardo Mendoza Santos
