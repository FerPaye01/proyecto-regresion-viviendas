# 🏠 ¿Cuánto vale una casa? — Proyecto 1: Regresión

Curso **Machine Learning en Producción – Despliegue Web** (ENEI – INEI).

Modelo de regresión que predice el **precio de venta (USD)** de una vivienda a partir de su tamaño,
calidad, estado y ubicación, desplegado como app web en **Streamlit**.

- **Base de datos:** [House Sales in King County, USA (Kaggle)](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction), 21,613 ventas entre mayo 2014 y mayo 2015.
- **Modelos comparados:** Regresión Lineal (base), Random Forest Regressor y Gradient Boosting Regressor (GridSearchCV, 5-fold).
- **Modelo elegido:** Gradient Boosting Regressor.

## Resultados

| Modelo | CV RMSE | RMSE test | MAE test | MAPE test | R² train | R² test | Peso |
|---|---|---|---|---|---|---|---|
| Regresión Lineal | $156,996 | $152,143 | $88,531 | 17.3 % | 0.824 | 0.812 | 0.01 MB |
| Random Forest | $152,853 | $141,684 | $78,969 | 15.3 % | 0.977 | 0.837 | 231 MB |
| **Gradient Boosting** ✅ | **$131,696** | **$124,261** | **$70,084** | **13.4 %** | 0.954 | **0.875** | 1.4 MB |

**¿Por qué Gradient Boosting?** Tiene el menor error y el mayor R² en validación cruzada y en TEST.
Sobreajusta menos que Random Forest (brecha de R² 0.08 contra 0.14). Además pesa 1.4 MB, mientras que el
Random Forest pesa 231 MB y GitHub no acepta archivos de más de 100 MB.

**¿Por qué la casa vale lo que vale?** (importancia por permutación en TEST)
1. Ubicación (código postal): +$139 mil de error si se desordena.
2. Área construida: +$115 mil.
3. Calidad de construcción: +$56 mil.
4. Le siguen el año de construcción, el área del terreno, la vista y el frente al agua.
   Habitaciones, baños, pisos y sótano casi no aportan cuando ya se conoce el área.

**Comprobación:** para la casa de ejemplo (190 m², terreno 700 m², 3 habitaciones, 2.5 baños, 2 pisos,
1995, calidad 8, código postal 98052) el notebook, `comprobar_vscode.py` y Streamlit dan **$568,054.99**.

## Archivos

| Archivo | Para qué sirve |
|---|---|
| `Regresion_Precio_Viviendas.ipynb` | Notebook de Jupyter con todo el proceso: contexto, limpieza, EDA, Boruta, Pipeline, tuning, métricas, importancia y guardado del modelo |
| `kc_house_data.csv` | Base de datos original de Kaggle |
| `modelo_gb_viviendas.joblib` | Pipeline entrenado (preprocesamiento + Gradient Boosting) |
| `metadatos_modelo.json` | Rangos del formulario, métricas e importancias que usa la app |
| `datos_despliegue.csv` | Casas de TEST con su precio real y el predicho por el notebook |
| `app_streamlit.py` | App web (formulario en la barra lateral) |
| `comprobar_vscode.py` | Comprueba desde VS Code que el modelo da los mismos resultados que la app |
| `requirements.txt` | Librerías y versiones para Streamlit Cloud |

## 1. Ejecutar el notebook (Jupyter / VS Code)

1. Abre la carpeta del proyecto en VS Code (**Archivo → Abrir carpeta**).
2. En la terminal (**Ver → Terminal**) crea y activa un ambiente virtual:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate        # Windows
   source venv/bin/activate       # Mac / Linux
   ```
   Si Windows bloquea la activación: en PowerShell ejecuta `Set-ExecutionPolicy RemoteSigned` y responde Sí.
3. Instala las librerías:
   ```bash
   pip install -r requirements.txt
   pip install seaborn Boruta ipykernel
   ```
4. Abre `Regresion_Precio_Viviendas.ipynb`, elige el kernel del ambiente `venv` y ejecuta todo (**Run All**).
   Tarda unos minutos (GridSearchCV). Al final vuelve a generar `modelo_gb_viviendas.joblib`,
   `metadatos_modelo.json`, `datos_despliegue.csv` y `requirements.txt`.

> El notebook ya viene ejecutado con sus resultados, y el modelo ya está guardado: puedes ir directo al paso 2.
> Si lo vuelves a ejecutar, el `requirements.txt` se actualiza con **tus** versiones; súbelo a GitHub junto con el nuevo `.joblib`.

## 2. Probar la app en tu computadora

```bash
streamlit run app_streamlit.py
```
Se abre en `http://localhost:8501`.

## 3. Comprobar que VS Code y Streamlit coinciden

```bash
python comprobar_vscode.py
```
- La **casa de ejemplo** del script tiene los mismos valores que el formulario al abrir la app: el precio debe ser idéntico.
- El script recalcula las predicciones de todo TEST y confirma que coinciden con el notebook.
- En la pestaña **Comprobar con casas de TEST** de la app eliges una fila y ves el precio real, el del notebook y el de la app.

## 4. Desplegar en la web (GitHub + Streamlit Community Cloud)

1. Crea un repositorio **público** en GitHub (por ejemplo `precio-viviendas-streamlit`).
2. Sube todos los archivos de esta carpeta (botón **Add file → Upload files**), **excepto** la carpeta `venv`.
3. Entra a https://share.streamlit.io e inicia sesión con tu cuenta de GitHub.
4. **Create app → Deploy a public app from GitHub**.
5. Repositorio: el tuyo · Rama: `main` · Archivo principal: `app_streamlit.py`.
6. En **Advanced settings** elige la **misma versión de Python** que usaste en tu computadora (por ejemplo 3.12 o 3.13).
7. **Deploy**. En 2–3 minutos tendrás tu enlace `https://<nombre>.streamlit.app` para compartirlo.

**Si la app muestra "No se pudo cargar el modelo":** la versión de scikit-learn de `requirements.txt` no es la misma con la que se guardó el `.joblib`. Vuelve a ejecutar el notebook en tu ambiente (eso regenera ambos archivos) y súbelos de nuevo.
