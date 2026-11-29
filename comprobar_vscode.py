"""
=====================================================================
 COMPROBACIÓN DESDE VS CODE
 Verifica que el modelo guardado da los mismos resultados que el
 notebook y que la app desplegada en Streamlit.
 Ejecutar en la terminal de VS Code:   python comprobar_vscode.py
=====================================================================
"""
import os

import joblib
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
modelo = joblib.load(os.path.join(BASE, "modelo_gb_viviendas.joblib"))

COLUMNAS = ["area_construida_m2", "area_terreno_m2", "habitaciones", "banos", "pisos",
            "anio_construccion", "frente_agua", "vista", "condicion", "calidad",
            "renovada", "tiene_sotano", "codigo_postal"]

# ------------------------------------------------------------------
# 1) Casa de ejemplo = valores por defecto del formulario de Streamlit
#    y sección 13 del notebook
# ------------------------------------------------------------------
obs = pd.DataFrame({
    "area_construida_m2": [190.0], "area_terreno_m2": [700.0], "habitaciones": [3], "banos": [2.5],
    "pisos": [2.0], "anio_construccion": [1995], "frente_agua": ["No"], "vista": ["Ninguna"],
    "condicion": ["Regular"], "calidad": ["8"], "renovada": ["No"], "tiene_sotano": ["No"],
    "codigo_postal": ["98052"],
})
print("=" * 70)
print("1) CASA DE EJEMPLO (valores por defecto de la app)")
print(obs.T.to_string(header=False))
print(f"\n   Precio predicho: ${modelo.predict(obs)[0]:,.2f}")
print("   -> Debe ser igual al que muestra Streamlit al abrir la app.")

# ------------------------------------------------------------------
# 2) Puedes cambiar estos valores y compararlos con los que ingreses
#    en el formulario de Streamlit
# ------------------------------------------------------------------
mi_casa = pd.DataFrame({
    "area_construida_m2": [250.0], "area_terreno_m2": [900.0], "habitaciones": [4], "banos": [3.0],
    "pisos": [2.0], "anio_construccion": [2005], "frente_agua": ["No"], "vista": ["Buena"],
    "condicion": ["Buena"], "calidad": ["9"], "renovada": ["No"], "tiene_sotano": ["Sí"],
    "codigo_postal": ["98004"],
})
print("=" * 70)
print("2) MI CASA (edita los valores en el script)")
print(f"   Precio predicho: ${modelo.predict(mi_casa)[0]:,.2f}")

# ------------------------------------------------------------------
# 3) Todo el conjunto TEST: comparar con las predicciones del notebook
# ------------------------------------------------------------------
test = pd.read_csv(os.path.join(BASE, "datos_despliegue.csv"), dtype={"codigo_postal": str})
pred = modelo.predict(test[COLUMNAS])
dif = (pred.round(2) - test["precio_predicho"]).abs().max()
print("=" * 70)
print(f"3) CONJUNTO TEST ({len(test)} casas)")
print(f"   Diferencia máxima vs notebook: ${dif:,.2f}  ->  {'COINCIDEN ✔' if dif < 0.01 else 'NO COINCIDEN ✘'}")
print("\n   Primeras 5 casas (elige la misma fila en la pestaña 'Comprobar' de Streamlit):")
muestra = test[["area_construida_m2", "codigo_postal", "calidad", "precio"]].head(5).copy()
muestra["predicho_vscode"] = pred[:5].round(2)
print(muestra.to_string())
print("=" * 70)
