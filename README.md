# 🌊 Proyecto Final Integral: Vigilancia Marítima y Pesquera Sostenible con IA

**Categoría Oficial en `datos.gob.mx`:** `#12 — Mar y costa`  
**Conjunto de Datos Oficial:** *Actividades de inspección y vigilancia pesquera y acuícola (2009–2024)* — **CONAPESCA**  
**URL Oficial del Dataset:** https://www.datos.gob.mx/busca/dataset/actividades_inspeccion_vigilancia_pesquera_acuicola

---

## 📌 1. Problemática Real y Enfoque de Impacto Social

La pesca ilegal, no declarada y no reglamentada (INDNR) amenaza los ecosistemas marinos y el sustento de miles de familias pesqueras ribereñas en los litorales de México (Pacífico Norte, Pacífico Sur, Golfo de México y Mar Caribe). Con recursos limitados de patrullaje, **CONAPESCA** y **SEMAR** requieren anticipar dónde, cuándo y bajo qué configuración operativa existe mayor probabilidad de detectar y retener producto pesquero en veda o artes de pesca prohibidas, equilibrando la vigilancia con programas de prevención social junto a las cooperativas costeras.

---

## 📊 2. Variables del Modelo Predictivo (`scikit-learn`)

- **Registros Oficiales Procesados (`pandas`):** 85,969 registros crudos unificados y limpiados en **5,820 operativos mensuales-estatales** (2009–2024).
- **Variables de Entrada ($X$, 9 variables — mínimo requerido: 4):**
  1. `region`: Región marítimo-pesquera (`pacifico norte`, `pacifico sur`, `golfo de mexico y mar caribe`, `aguas interiores`).
  2. `estado`: Entidad federativa (32 entidades unificadas).
  3. `mes_num`: Mes del operativo (`1` a `12`, captura ciclos biológicos y temporadas de veda).
  4. `anio`: Año del operativo (`2009` a `2024+`).
  5. `inspecciones_realizadas`: Actas e inspecciones ejecutadas en el mes.
  6. `recorridos_acuaticos`: Patrullajes marítimos y en sistemas lagunares/estuarinos.
  7. `recorridos_terrestres`: Patrullajes en franja costera y puntos de desembarque.
  8. `puntos_revision`: Puntos de control instalados en muelles y rutas de transporte.
  9. `platicas_prevencion`: Sesiones de concientización y prevención con pescadores.
- **Variable Objetivo ($y$):**
  - `incidencia_decomiso_pesquero`:
    - `1` = Se registró retención precautoria de producto pesquero (kg) o artes de pesca prohibidas.
    - `0` = Operativo mensual sin decomisos de producto ni artes prohibidas.
- **Desempeño del Modelo Exportado (`modelo_mar_y_costa.pkl`):**
  - **Algoritmo ganador:** `RandomForestClassifier` (comparado contra `HistGradientBoostingClassifier`).
  - **`accuracy_score` en Test (20% estratificado):** **96.22%** *(supera ampliamente el ≥ 80% requerido)*.
  - **ROC-AUC:** **0.9837** | **F1-Score:** **97.17%**.

---

## 🤖 3. Integración con Streamlit + Groq API

- **Dashboard interactivo (`app.py`):** Controles dinámicos en barra lateral, tarjetas `st.metric`, gráfica de distribución `predict_proba()`, simulación de curva estacional (Ene–Dic), exploración histórica nacional e importancia de variables.
- **Detección Dinámica de Modelo Activo en Groq API:** La función `detectar_modelos_activos_groq()` consulta en vivo `client.models.list()` para seleccionar automáticamente un LLM activo (ej. `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `llama-4-scout`), con *fallback* automático ante cambios de catálogo en Groq.

---

## 🚀 4. Ejecución Local y Despliegue en Streamlit Community Cloud

> **Nota importante:** Este proyecto ya se encuentra en una ruta local **fuera de OneDrive** (`C:\Users\david\.gemini\antigravity\scratch\mar_y_costa_proyecto`), tal como lo indican los lineamientos.

### A) Ejecución Local
```powershell
cd C:\Users\david\.gemini\antigravity\scratch\mar_y_costa_proyecto
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```
*(Para usar Groq localmente, copia `.streamlit/secrets.toml.example` a `.streamlit/secrets.toml` y coloca tu clave `GROQ_API_KEY`, o escríbela directamente en la barra lateral de la app).*

### B) Subir a GitHub y Desplegar en Streamlit Community Cloud
1. Crea un repositorio nuevo y público/privado en GitHub (por ejemplo: `mar-y-costa-ia-datosgob`).
2. En la terminal dentro de la carpeta del proyecto ejecuta:
   ```powershell
   git init
   git add .
   git commit -m "Proyecto Final Mar y Costa - datos.gob.mx + ML + Groq"
   git branch -M main
   git remote add origin https://github.com/TU_USUARIO/mar-y-costa-ia-datosgob.git
   git push -u origin main
   ```
3. Entra a [https://share.streamlit.io](https://share.streamlit.io) -> **Create app**:
   - **Repository:** `TU_USUARIO/mar-y-costa-ia-datosgob`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Haz clic en **Advanced settings... -> Secrets** y pega:
   ```toml
   GROQ_API_KEY = "gsk_TU_API_KEY_REAL_DE_GROQ"
   ```
5. Haz clic en **Deploy!**.

---

## 🎤 5. Guion Ejecutivo para la Exposición Breve (Pitch de 4 Minutos)

### ⏱️ Minuto 0:00 – 1:00 | 1. Categoría y Dataset Oficial Elegido
> *"Buenos días/tardes. Nuestro equipo trabajó la **Categoría #12: Mar y costa** de la Plataforma Nacional de Datos Abiertos (`datos.gob.mx`). Descargamos los archivos `.csv` oficiales de la **CONAPESCA** titulados **'Actividades de inspección y vigilancia pesquera y acuícola (2009–2024)'**, que concentran más de **85,900 registros oficiales** sobre patrullajes marítimos, puntos de revisión y retenciones precautorias en todo México. El problema real que resolvemos es optimizar la detección de pesca ilegal en épocas de veda para proteger las especies marinas y el ingreso legal de las familias pesqueras costeras."*

### ⏱️ Minuto 1:00 – 2:00 | 2. Limpieza, Variables ($X, y$) y Precisión del Modelo
> *"Con `pandas` estandarizamos entidades, limpiamos valores nulos y consolidamos **5,820 operativos mensuales-estatales**. Definimos **9 variables de entrada ($X$)** —superando el mínimo de 4—: región marítima, estado, mes, año, inspecciones realizadas, recorridos acuáticos, recorridos terrestres, puntos de revisión y pláticas de prevención. Nuestra variable objetivo ($y$) predice si el operativo registrará **decomiso precautorio de producto ilegal o artes prohibidas**. Entrenamos y comparamos modelos en `scikit-learn`, exportando un `RandomForestClassifier` en `.pkl` que alcanzó una precisión (**`accuracy_score`**) de **96.22%** y un **ROC-AUC de 0.9837**, superando ampliamente el 80% requerido."*

### ⏱️ Minuto 2:00 – 3:00 | 3. Propuesta Estratégica Generada por Groq API
> *"Integramos **Groq API** con detección dinámica de modelos activos mediante `client.models.list()`. A partir de la probabilidad `predict_proba()` calculada por el modelo ML, la IA no solo sugiere cómo redistribuir embarcaciones de vigilancia entre CONAPESCA y SEMAR, sino que diseña acciones de **impacto social**: apoyo a cooperativas ribereñas durante vedas, trazabilidad en muelles y talleres preventivos para evitar criminalizar la pesca artesanal de subsistencia."*

### ⏱️ Minuto 3:00 – 4:00 | 4. Demo en Vivo en Streamlit Cloud
> *(Mostrar pantalla en vivo)*:
> 1. Seleccionar en la barra lateral **Pacífico Norte -> Sinaloa -> Mayo** y mover los sliders de **Recorridos Acuáticos** e **Inspecciones** para ver cómo cambian las tarjetas `st.metric`, la barra de `predict_proba()` y la curva estacional de 12 meses.
> 2. Hacer clic en **"Generar Propuesta Estratégica y de Impacto Social con Groq IA"** y mostrar el diagnóstico táctico y los KPIs generados en segundos.
> 3. Mostrar brevemente las pestañas de **Exploración Histórica Nacional** e **Importancia de Variables / Matriz de Confusión**.
