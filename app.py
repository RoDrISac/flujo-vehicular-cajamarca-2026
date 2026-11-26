import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

BASE = Path(__file__).parent

# 1. Configuración de página
st.set_page_config(
    page_title="Flujo vehicular Cajamarca — Equipo 6",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos CSS personalizados
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        text-align: center;
        margin-bottom: 1.0rem;
    }
    .status-badge-green {
        background-color: #DEF7EC;
        color: #03543F;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .status-badge-yellow {
        background-color: #FEF08A;
        color: #854D0E;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .status-badge-red {
        background-color: #FDE8E8;
        color: #9B1C1C;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

VIAS = ["Av. Hoyos Rubio", "Av. Atahualpa", "Av. Los Héroes"]
ETIQUETA_VIA = {"Av. Hoyos Rubio": "Av. Hoyos Rubio (Evitamiento Norte)",
                "Av. Atahualpa": "Av. Atahualpa (Evitamiento Sur)",
                "Av. Los Héroes": "Av. Los Héroes"}
COLOR_VIA = {"Av. Atahualpa": "#2a78d6", "Av. Hoyos Rubio": "#eb6834", "Av. Los Héroes": "#1baf7a"}
GRIS, GRIS_OSCURO = "#8a8984", "#52514e"
DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
CATEGORIAS = {"auto": "Auto", "mototaxi": "Mototaxi", "moto": "Moto", "combi": "Combi", "bus": "Bus", "camion": "Camión"}
HORAS = np.arange(7.0, 20.0, 0.25)          # rango del dataset: 07:00 a 19:45


# 2. Cargar modelo, metadatos y datos
@st.cache_resource
def cargar_modelo():
    meta = json.loads((BASE / "modelos" / "metadatos.json").read_text(encoding="utf-8"))
    modelo = xgb.XGBRegressor()
    modelo.load_model(BASE / meta["modelo_final"]["archivo"])
    return modelo, meta


@st.cache_data
def cargar_datos():
    raw = pd.read_csv(BASE / "data" / "raw" / "aforos_cajamarca.csv", parse_dates=["fecha_hora"])
    raw["hora"] = raw.fecha_hora.dt.hour + raw.fecha_hora.dt.minute / 60
    raw["dia_semana"] = raw.fecha_hora.dt.dayofweek
    pred = pd.read_csv(BASE / "data" / "processed" / "predicciones_prueba.csv", parse_dates=["fecha_hora"])
    pred["hora"] = pred.fecha_hora.dt.hour + pred.fecha_hora.dt.minute / 60
    return raw, pred


try:
    modelo, meta = cargar_modelo()
    raw, pred_prueba = cargar_datos()
except Exception as e:  # archivos faltantes o corruptos
    st.error(f"No se pudo cargar el modelo o los datos: {e}")
    st.stop()

VARIABLES = meta["modelo_final"]["variables"]
CALENDARIO = {"hora", *[f"dia_{k}" for k in range(7)], *meta["via_columnas"].values()}
if not set(VARIABLES) <= CALENDARIO:
    st.error("Esta versión de la app solo admite el modelo de calendario (hora, día y corredor).")
    st.stop()


def hora_texto(h):
    return f"{int(h):02d}:{int(round((h - int(h)) * 60)):02d}"


def construir_X(via, dia, horas):
    X = pd.DataFrame({"hora": np.asarray(horas, dtype=float)})
    for k in range(7):
        X[f"dia_{k}"] = int(dia == k)
    for v, col in meta["via_columnas"].items():
        X[col] = int(v == via)
    return X[VARIABLES]


def nivel(vol, p50, p85):
    if vol >= p85:
        return "Alto", '<span class="status-badge-red">🔴 CONGESTIÓN ALTA</span>'
    if vol >= p50:
        return "Moderado", '<span class="status-badge-yellow">🟡 MODERADO</span>'
    return "Bajo", '<span class="status-badge-green">🟢 BAJO</span>'


# Encabezado principal
st.markdown('<div class="main-header">🚦 Sistema Predictivo de Flujo Vehicular — Cajamarca</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Modelo de Machine Learning (XGBoost) que estima el flujo vehicular por corredor '
            'como apoyo a la gestión del tránsito</div>', unsafe_allow_html=True)
naturaleza = meta["dataset"]["naturaleza"]
st.caption(f"⚠️ Datos: {naturaleza[:1].lower() + naturaleza[1:]}, del {meta['dataset']['desde']} al "
           f"{meta['dataset']['hasta']}. Los resultados son de un proyecto académico y no reemplazan un aforo de campo.")

# 3. Barra lateral
st.sidebar.header("⚙️ Parámetros")
via = st.sidebar.selectbox("Corredor vial", VIAS, format_func=lambda v: ETIQUETA_VIA[v])
umb = meta["umbrales"][via]
p50, p85 = umb["P50"], umb["P85"]
margen = meta["margen_alerta"]
err_via = meta["por_corredor"][via]
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Umbrales del corredor** (calculados con los días de entrenamiento)\n\n"
                    f"- Mediana (P50): **{p50:.0f}** veh/15 min\n- Congestión alta (P85): **{p85:.0f}** veh/15 min")
st.sidebar.markdown(f"**Error del modelo en este corredor** (prueba)\n\n"
                    f"- R² = {err_via['R2']:.3f} · MAPE = {err_via['MAPE']:.2f} %\n- RMSE = {err_via['RMSE']:.1f} veh/15 min")

tab_est, tab_val, tab_info = st.tabs(["📈 Estimación", "✅ Validación con datos de prueba", "📚 Ficha técnica"])

# 4. Pestaña de estimación
with tab_est:
    c1, c2 = st.columns(2)
    dia_nom = c1.selectbox("Día de la semana", DIAS, index=0)
    dia = DIAS.index(dia_nom)
    hora = c2.select_slider("Hora de inicio del intervalo de 15 min", options=list(HORAS), value=8.0,
                            format_func=hora_texto)

    t0 = time.perf_counter()
    pred = float(modelo.predict(construir_X(via, dia, [hora]))[0])
    latencia_ms = (time.perf_counter() - t0) * 1000
    perfil = modelo.predict(construir_X(via, dia, HORAS))
    nivel_txt, badge = nivel(pred, p50, p85)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Flujo estimado (15 min)", f"{pred:.0f} veh", help="Volumen estimado para el intervalo elegido.")
    k1.caption(f"Error típico en este corredor: ± {err_via['RMSE']:.0f} veh (RMSE de prueba)")
    k2.metric("Tasa de flujo equivalente", f"{4 * pred:.0f} veh/h", help="Flujo de 15 min multiplicado por 4.")
    with k3:
        st.write("**Nivel de congestión:**")
        st.markdown(badge, unsafe_allow_html=True)
        if nivel_txt != "Alto" and pred >= p85 * (1 - margen):
            st.caption(f"⚠️ A menos de {margen:.1%} del umbral alto: alerta temprana.")
    k4.metric("Tiempo de respuesta", f"{latencia_ms:.1f} ms", help="Criterio de éxito: menos de 2 s.")

    g1, g2 = st.columns([6, 4])
    with g1:
        st.subheader("Perfil estimado del día")
        etiquetas = [hora_texto(h) for h in HORAS]
        hist = raw[(raw.via == via) & (raw.dia_semana == dia) &
                   (raw.fecha_hora.dt.strftime("%Y-%m-%d") <= meta["dataset"]["particion"]["entrenamiento"][1])]
        hist = hist.groupby("hora").volumen.mean().reindex(HORAS)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=etiquetas + etiquetas[::-1],
                                 y=list(perfil + err_via["RMSE"]) + list((perfil - err_via["RMSE"])[::-1]),
                                 fill="toself", fillcolor="rgba(42,120,214,0.12)", line=dict(width=0),
                                 hoverinfo="skip", name="± RMSE"))
        fig.add_trace(go.Scatter(x=etiquetas, y=hist.values, mode="lines", name=f"Promedio observado ({dia_nom.lower()}, entrenamiento)",
                                 line=dict(color=GRIS_OSCURO, width=1.5, dash="dot")))
        fig.add_trace(go.Scatter(x=etiquetas, y=perfil, mode="lines", name="Estimado por el modelo",
                                 line=dict(color=COLOR_VIA[via], width=2.5)))
        fig.add_trace(go.Scatter(x=[hora_texto(hora)], y=[pred], mode="markers", name="Intervalo elegido",
                                 marker=dict(color=COLOR_VIA[via], size=12, line=dict(color="white", width=2))))
        fig.add_hline(y=p85, line_dash="dash", line_color=GRIS, annotation_text=f"P85 = {p85:.0f}",
                      annotation_position="top left")
        fig.add_hline(y=p50, line_dash="dot", line_color=GRIS, annotation_text=f"P50 = {p50:.0f}",
                      annotation_position="top left")
        fig.update_layout(xaxis_title="Hora del día", yaxis_title="Vehículos / 15 min", hovermode="x unified",
                          height=420, margin=dict(l=20, r=20, t=40, b=20),
                          legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"), xaxis=dict(nticks=14))
        st.plotly_chart(fig)
    with g2:
        st.subheader("Composición vehicular registrada")
        comp = raw[raw.via == via][list(CATEGORIAS)].sum().rename(index=CATEGORIAS)
        fig_pie = px.pie(names=comp.index, values=comp.values,
                         color_discrete_sequence=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"])
        fig_pie.update_traces(textposition="inside", textinfo="percent+label", sort=False)
        fig_pie.update_layout(height=400, margin=dict(l=20, r=20, t=20, b=20), showlegend=False)
        st.plotly_chart(fig_pie)
        st.caption("Promedio de todo el periodo del dataset. No es una predicción.")

    st.info("Esta app estima el **volumen** de vehículos. No emite directivas de semaforización ni niveles de servicio "
            "HCM: el HCM define el nivel de servicio por demoras, que este dataset no contiene, y el control semafórico "
            "está fuera del alcance del proyecto (sección 1.4 del informe).")

# 5. Pestaña de validación
with tab_val:
    st.markdown("Comparación del flujo **observado** y del **estimado** en los días de prueba, que el modelo no vio "
                "durante el entrenamiento ni la selección.")
    fechas = sorted(pred_prueba.fecha_hora.dt.normalize().unique())
    f_sel = st.selectbox("Día de prueba", fechas,
                         format_func=lambda f: f"{DIAS[pd.Timestamp(f).dayofweek]} {pd.Timestamp(f):%d/%m/%Y}")
    s = pred_prueba[(pred_prueba.via == via) & (pred_prueba.fecha_hora.dt.normalize() == f_sel)]
    e = s.volumen - s.pred_final
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE del día", f"{e.abs().mean():.1f} veh")
    m2.metric("MAPE del día", f"{(e.abs() / s.volumen).mean() * 100:.2f} %")
    m3.metric("Intervalos 'Alto' observados", int((s.volumen >= p85).sum()))
    m4.metric("…detectados por el modelo", int(((s.volumen >= p85) & (s.pred_final >= p85)).sum()))
    fig_v = go.Figure()
    fig_v.add_trace(go.Scatter(x=s.hora.map(hora_texto), y=s.volumen, mode="lines+markers", name="Observado",
                               line=dict(color=GRIS_OSCURO, width=2), marker=dict(size=5)))
    fig_v.add_trace(go.Scatter(x=s.hora.map(hora_texto), y=s.pred_final, mode="lines", name="Estimado",
                               line=dict(color=COLOR_VIA[via], width=2.5)))
    fig_v.add_hline(y=p85, line_dash="dash", line_color=GRIS, annotation_text=f"P85 = {p85:.0f}",
                    annotation_position="top left")
    fig_v.update_layout(xaxis_title="Hora del día", yaxis_title="Vehículos / 15 min", hovermode="x unified",
                        height=420, margin=dict(l=20, r=20, t=40, b=20),
                        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
                        xaxis=dict(nticks=14))
    st.plotly_chart(fig_v)
    st.caption(f"Días de prueba: {meta['dataset']['particion']['prueba'][0]} a {meta['dataset']['particion']['prueba'][1]}. "
               "Los umbrales son los del corredor seleccionado.")

# 6. Pestaña de ficha técnica
with tab_info:
    mf = meta["modelo_final"]
    hp = mf["hiperparametros"]
    comp = meta["comparacion_prueba"][mf["nombre"]]
    cl = meta["clasificacion_alto"]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
**Modelo**
* **Algoritmo:** XGBoost Regressor, elegido por el menor RMSE de validación entre regresión lineal, Random Forest, XGBoost y LSTM.
* **Variables:** hora, día de la semana y corredor. Se eligieron en validación; los rezagos y el clima no mejoraron el error.
* **Hiperparámetros:** learning_rate = {hp['learning_rate']}, max_depth = {hp['max_depth']}, subsample = {hp['subsample']}, reg_lambda = {hp['reg_lambda']}, árboles = {hp['n_estimators']}.
* **Datos:** {str(meta['dataset']['registros'])[:-3]} {str(meta['dataset']['registros'])[-3:]} registros de 15 min ({meta['dataset']['dias']} días, 07:00–19:45) en tres corredores. Clima de Open-Meteo (-7.1638, -78.5003).
* **Partición cronológica por días:** entrenamiento {meta['dataset']['particion']['entrenamiento'][0]} a {meta['dataset']['particion']['entrenamiento'][1]}, validación hasta {meta['dataset']['particion']['validacion'][1]}, prueba hasta {meta['dataset']['particion']['prueba'][1]}.
""")
    with c2:
        ok = lambda b: "✅" if b else "❌"
        r2v = [meta["por_corredor"][v]["R2"] for v in VIAS]
        st.markdown(f"""
**Métricas en prueba**
* **R² global:** {comp['R2']:.4f} {ok(comp['R2'] >= .85)} · **por corredor:** {', '.join(f'{v.replace("Av. ", "")} {x:.3f}' for v, x in zip(VIAS, r2v))} {ok(min(r2v) >= .85)}
* **MAPE:** {comp['MAPE']:.2f} % {ok(comp['MAPE'] <= 15)} · **RMSE:** {comp['RMSE']:.2f} veh/15 min
* **Mejora frente a la regresión lineal:** {comp['Mejora vs RL %']:.1f} % {ok(comp['Mejora vs RL %'] >= 20)}
* **Brecha de generalización:** {comp['Brecha %']:.2f} % {ok(comp['Brecha %'] <= 10)}
* **Recall de congestión alta (P85):** {cl['estandar']['Recall']:.1f} % {ok(cl['estandar']['Recall'] >= 80)} · con alerta calibrada: {cl['alerta_calibrada']['Recall']:.1f} % {ok(cl['alerta_calibrada']['Recall'] >= 80)}
* **Tiempo de respuesta:** {meta['latencia_ms']:.1f} ms ✅
""")
    st.markdown("**Comparación de modelos en el conjunto de prueba**")
    tabla = pd.DataFrame(meta["comparacion_prueba"]).T[["RMSE val", "R2", "MAPE", "MAE", "RMSE", "Brecha %", "Mejora vs RL %"]]
    st.dataframe(tabla.style.format("{:.3f}"))
    nota_recall = ("* El recall de congestión alta no llega al 80 %: el modelo suaviza los picos." if cl["estandar"]["Recall"] < 80
                   else "* El recall de congestión alta supera el 80 %.")
    st.markdown(f"""
**Limitaciones**
* El dataset es secundario y reconstruido: la composición vehicular y muchos conteos se repiten entre días. Por eso el
  modelo aprende sobre todo el perfil por hora, día y corredor. Con aforos de campo, los rezagos y el clima podrían aportar.
{nota_recall}
* Solo estima entre las 07:00 y las 19:45, que es el rango de los datos.
""")
    st.caption("Proyecto del curso Sistemas Inteligentes y Machine Learning — Equipo 6: Luis Asencio, José Muñoz, "
               "Maria Quispe, Rodrigo Sánchez, Yeber Tasilla. Docente: Mg. Carlos Eduardo Mendoza Santos. Universidad Privada del Norte (UPN).")
