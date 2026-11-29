"""
=====================================================================
 PROYECTO 1 - REGRESIÓN: ¿Cuánto vale una casa?
 App web con Streamlit · Modelo: Gradient Boosting Regressor (Pipeline)
 Curso: Machine Learning en Producción - Despliegue Web (ENEI - INEI)
=====================================================================
 EJECUTAR EN VS CODE (terminal, dentro de la carpeta del proyecto):
   python -m venv venv
   .\\venv\\Scripts\\activate          (Windows)   |   source venv/bin/activate  (Mac/Linux)
   pip install -r requirements.txt
   streamlit run app_streamlit.py

 Archivos que deben estar en la MISMA carpeta:
   modelo_gb_viviendas.joblib · metadatos_modelo.json · datos_despliegue.csv
=====================================================================
"""
import json
import os

import joblib
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="¿Cuánto vale una casa?", page_icon="🏠", layout="wide")


# ------------------------------------------------------------------ Carga
@st.cache_resource
def cargar_modelo():
    return joblib.load(os.path.join(BASE, "modelo_gb_viviendas.joblib"))


@st.cache_data
def cargar_metadatos():
    with open(os.path.join(BASE, "metadatos_modelo.json"), encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def cargar_test():
    return pd.read_csv(os.path.join(BASE, "datos_despliegue.csv"), dtype={"codigo_postal": str})


try:
    modelo = cargar_modelo()
except Exception as e:  # versión de scikit-learn distinta a la del entrenamiento, archivo faltante, etc.
    st.error("No se pudo cargar `modelo_gb_viviendas.joblib`. Verifica que el archivo esté en la carpeta "
             "y que `requirements.txt` tenga la misma versión de scikit-learn con la que se entrenó.\n\n"
             f"Detalle: {e}")
    st.stop()

META = cargar_metadatos()
TEST = cargar_test()
NUM, CAT = META["numericas"], META["categoricas"]
R = META["rangos"]
COLUMNAS = NUM + CAT

ORDEN_VISTA = ["Ninguna", "Regular", "Buena", "Muy buena", "Excelente"]
ORDEN_CONDICION = ["Mala", "Regular", "Buena", "Muy buena"]
ORDEN_CALIDAD = ["Baja (≤5)", "6", "7", "8", "9", "10", "Lujo (11-13)"]
ZONAS = sorted(META["categorias"]["codigo_postal"])
MED_ZONA = META["mediana_por_zona"]
NOMBRES = {
    "area_construida_m2": "Área construida", "area_terreno_m2": "Área del terreno",
    "habitaciones": "Habitaciones", "banos": "Baños", "pisos": "Pisos",
    "anio_construccion": "Año de construcción", "frente_agua": "Frente al agua", "vista": "Vista",
    "condicion": "Condición", "calidad": "Calidad de construcción", "renovada": "Renovada",
    "tiene_sotano": "Tiene sótano", "codigo_postal": "Ubicación (código postal)",
}

# Casa por defecto: la misma del notebook (sección 13) para comprobar que ambos coinciden
DEFAULT = {
    "area_construida_m2": 190.0, "area_terreno_m2": 700.0, "habitaciones": 3, "banos": 2.5,
    "pisos": 2.0, "anio_construccion": 1995, "frente_agua": "No", "vista": "Ninguna",
    "condicion": "Regular", "calidad": "8", "renovada": "No", "tiene_sotano": "No",
    "codigo_postal": "98052",
}
for k, v in DEFAULT.items():
    st.session_state.setdefault(k, v)


def predecir(entrada: dict) -> float:
    obs = pd.DataFrame([entrada])[COLUMNAS]
    return float(modelo.predict(obs)[0])


def cargar_casa_test():
    """Copia al formulario una casa del conjunto TEST elegida por el usuario."""
    fila = TEST.iloc[st.session_state["casa_test"]]
    for c in COLUMNAS:
        v = fila[c]
        if c in ("habitaciones", "anio_construccion"):
            v = int(v)
        elif c in ("area_construida_m2", "area_terreno_m2", "banos", "pisos"):
            v = float(v)
        else:
            v = str(v)
        st.session_state[c] = v
    st.session_state["entrada"] = {c: st.session_state[c] for c in COLUMNAS}


def resetear():
    for k, v in DEFAULT.items():
        st.session_state[k] = v
    st.session_state["entrada"] = dict(DEFAULT)


# ------------------------------------------------------------------ Barra lateral (formulario)
st.sidebar.header("🏠 Datos de la vivienda")
with st.sidebar.form("formulario"):
    st.markdown("**Tamaño**")
    st.slider("Área construida (m²)", min_value=25.0, max_value=float(int(R["area_construida_m2"]["max"]) + 1),
              step=0.1, format="%.1f", key="area_construida_m2")
    st.number_input(f"Área del terreno (m²) · mín {R['area_terreno_m2']['min']:.0f}",
                    min_value=float(R["area_terreno_m2"]["min"]), max_value=float(R["area_terreno_m2"]["max"]),
                    step=50.0, key="area_terreno_m2")
    st.slider("Habitaciones", 1, int(R["habitaciones"]["max"]), key="habitaciones")
    st.select_slider("Baños (0.5 = medio baño)", options=META["valores_banos"], key="banos")
    st.select_slider("Pisos", options=META["valores_pisos"], key="pisos")
    st.slider("Año de construcción", int(R["anio_construccion"]["min"]), int(R["anio_construccion"]["max"]),
              key="anio_construccion")

    st.markdown("**Calidad y estado**")
    st.select_slider("Calidad de construcción (escala del condado)", options=ORDEN_CALIDAD, key="calidad")
    st.selectbox("Condición / conservación", ORDEN_CONDICION, key="condicion")
    c1, c2 = st.columns(2)
    with c1:
        st.radio("Renovada", ["No", "Sí"], horizontal=True, key="renovada")
    with c2:
        st.radio("Sótano", ["No", "Sí"], horizontal=True, key="tiene_sotano")

    st.markdown("**Ubicación y entorno**")
    st.selectbox("Código postal", ZONAS, key="codigo_postal",
                 format_func=lambda z: f"{z} · mediana ${MED_ZONA[z] / 1000:,.0f} mil")
    st.select_slider("Vista", options=ORDEN_VISTA, key="vista")
    st.radio("Frente al agua (lago o mar)", ["No", "Sí"], horizontal=True, key="frente_agua")

    enviado = st.form_submit_button("Predecir", type="primary", use_container_width=True)

st.sidebar.button("Resetear", on_click=resetear, use_container_width=True)

if enviado or "entrada" not in st.session_state:
    st.session_state["entrada"] = {c: st.session_state[c] for c in COLUMNAS}
entrada = st.session_state["entrada"]
precio = predecir(entrada)
MAE = META["metricas_test"]["MAE"]
MAPE = META["metricas_test"]["MAPE"]

# ------------------------------------------------------------------ Página principal
st.title("¿Cuánto vale una casa?")
st.caption(f"Modelo de regresión **{META['modelo']}** entrenado con {META['registros']:,} ventas de viviendas "
           "del condado de King, EE. UU. (Kaggle). Completa el formulario de la izquierda y pulsa **Predecir**.")

tab_pred, tab_modelo, tab_test = st.tabs(["Predicción", "Cómo se eligió el modelo", "Comprobar con casas de TEST"])

with tab_pred:
    col_a, col_b = st.columns([3, 2], gap="large")
    with col_a:
        st.markdown("##### Precio estimado")
        st.markdown(f"<p style='font-size:52px; font-weight:700; color:#1f6f8b; margin:0'>${precio:,.2f}</p>",
                    unsafe_allow_html=True)
        st.write(f"Rango probable: **${max(precio - MAE, 0):,.0f} – ${precio + MAE:,.0f}** "
                 f"(± error medio del modelo, MAE = ${MAE:,.0f}; error porcentual medio {MAPE:.1%}).")
        m1, m2, m3 = st.columns(3)
        m1.metric("Precio por m² construido", f"${precio / entrada['area_construida_m2']:,.0f}")
        med = MED_ZONA[entrada["codigo_postal"]]
        m2.metric("Mediana de la zona", f"${med:,.0f}", f"{(precio / med - 1):+.0%} vs zona")
        m3.metric("Área construida", f"{entrada['area_construida_m2']:,.1f} m²")
    with col_b:
        st.markdown("##### DataFrame de entradas")
        st.caption("Es exactamente lo que recibe el Pipeline; úsalo para comprobar con VS Code.")
        st.dataframe(pd.DataFrame([entrada])[COLUMNAS].T.rename(columns={0: "valor"}).astype(str),
                     use_container_width=True)

    st.markdown("##### ¿Qué pesa más en el precio?")
    imp = pd.DataFrame(META["importancia"])
    imp["Variable"] = imp["feature"].map(NOMBRES)
    st.dataframe(imp[["Variable", "importances_mean"]], hide_index=True, use_container_width=True,
                 column_config={"importances_mean": st.column_config.ProgressColumn(
                     "Aumento del error (USD) si se desordena la variable", format="$%.0f",
                     min_value=0.0, max_value=float(imp["importances_mean"].max()))})

with tab_modelo:
    st.markdown("""
- **Problema:** regresión supervisada. Predecir el **precio de venta (USD)** de una vivienda.
- **Datos:** *House Sales in King County, USA* (Kaggle). Ventas de mayo 2014 a mayo 2015.
- **Preprocesamiento:** se eliminaron columnas redundantes y registros incoherentes, las áreas se pasaron a m²,
  se reagruparon categorías escasas de `condicion` y `calidad`, y un `Pipeline` aplica imputación,
  estandarización (numéricas) y One-Hot Encoding (categóricas).
- **Validación:** 80% TRAIN / 20% TEST y GridSearchCV con validación cruzada 5-fold.
""")
    comp = pd.DataFrame(META["comparacion"])
    st.dataframe(comp, hide_index=True, use_container_width=True, column_config={
        "CV RMSE": st.column_config.NumberColumn(format="$%.0f"),
        "RMSE train": st.column_config.NumberColumn(format="$%.0f"),
        "RMSE test": st.column_config.NumberColumn(format="$%.0f"),
        "MAE test": st.column_config.NumberColumn(format="$%.0f"),
        "MAPE test": st.column_config.NumberColumn(format="percent"),
        "R2 train": st.column_config.NumberColumn(format="%.3f"),
        "R2 test": st.column_config.NumberColumn(format="%.3f"),
        "Peso (MB)": st.column_config.NumberColumn(format="%.1f MB"),
    })
    mt = META["metricas_test"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R² (TEST)", f"{mt['R2']:.3f}")
    c2.metric("RMSE (TEST)", f"${mt['RMSE']:,.0f}")
    c3.metric("MAE (TEST)", f"${mt['MAE']:,.0f}")
    c4.metric("MAPE (TEST)", f"{mt['MAPE']:.1%}")
    hp = ", ".join(f"{k} = {v}" for k, v in META["hiperparametros"].items())
    peso = {r["Modelo"]: r["Peso (MB)"] for r in META["comparacion"]}
    st.success(f"**Modelo elegido: {META['modelo']}** ({hp}). Tiene el menor error y el mayor R² en "
               f"validación cruzada y en TEST, sobreajusta menos que el Random Forest y su archivo pesa "
               f"{peso.get('Gradient Boosting', 0):.1f} MB, frente a {peso.get('Random Forest', 0):.0f} MB del "
               "Random Forest (GitHub no acepta archivos de más de 100 MB).")

with tab_test:
    st.write("Elige una casa del conjunto TEST (no usada en el entrenamiento). Se carga en el formulario y puedes "
             "comparar el precio real con el predicho. El mismo valor debe salir en `comprobar_vscode.py`.")
    st.selectbox("Casa de TEST (primeras 300)", options=list(range(min(300, len(TEST)))), key="casa_test",
                 on_change=cargar_casa_test,
                 format_func=lambda i: f"Fila {i} · {TEST.iloc[i]['area_construida_m2']:.0f} m² · "
                                       f"zona {TEST.iloc[i]['codigo_postal']} · real ${TEST.iloc[i]['precio']:,.0f}")
    fila = TEST.iloc[st.session_state.get("casa_test", 0)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Precio real", f"${fila['precio']:,.0f}")
    c2.metric("Predicho en el notebook", f"${fila['precio_predicho']:,.2f}")
    pred_app = predecir({c: fila[c] for c in COLUMNAS})
    c3.metric("Predicho por esta app", f"${pred_app:,.2f}")
    if abs(pred_app - fila["precio_predicho"]) < 0.01:
        st.success("✔ La predicción de la app coincide con la del notebook.")
    else:
        st.error("✘ No coincide: revisa que el .joblib y requirements.txt sean los del último entrenamiento.")
    st.dataframe(TEST.head(20), hide_index=True, use_container_width=True)

st.caption("Proyecto académico · Curso Machine Learning en Producción – Despliegue Web (ENEI – INEI). "
           "Datos: Kaggle, House Sales in King County, USA.")
