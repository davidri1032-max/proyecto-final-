"""
Dashboard Interactivo: Inteligencia Predictiva para Vigilancia Marítima y Pesquera Sostenible
Categoría Oficial #12: Mar y costa — Plataforma Nacional de Datos Abiertos (datos.gob.mx)
"""

from pathlib import Path
import os
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from groq import Groq

# -----------------------------------------------------------------------------
# Configuración de página
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Mar y Costa • Vigilancia Pesquera IA (datos.gob.mx)",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelo_mar_y_costa.pkl"
CLEAN_DATA_PATH = BASE_DIR / "data" / "dataset_limpio_inspeccion_pesquera.csv"

MESES_ES = {
    1: "Enero",
    2: "Febrero",
    3: "Marzo",
    4: "Abril",
    5: "Mayo",
    6: "Junio",
    7: "Julio",
    8: "Agosto",
    9: "Septiembre",
    10: "Octubre",
    11: "Noviembre",
    12: "Diciembre",
}

REGIONES_LABEL = {
    "pacifico norte": "🌊 Pacífico Norte (BC, BCS, Sonora, Sinaloa, Nayarit)",
    "pacifico sur": "🌴 Pacífico Sur (Jalisco, Colima, Michoacán, Guerrero, Oaxaca, Chiapas)",
    "golfo de mexico y mar caribe": "⚓ Golfo de México y Mar Caribe (Tamaulipas a Quintana Roo)",
    "aguas interiores": "🏞️ Aguas Interiores y Embalses Continentales",
}

# -----------------------------------------------------------------------------
# Estilos CSS modernos tipo Datatón
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #0c4a6e 55%, #0284c7 100%);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 16px;
        padding: 24px 28px;
        color: #f8fafc;
        margin-bottom: 18px;
        box-shadow: 0 10px 25px rgba(2, 132, 199, 0.18);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.2);
        border: 1px solid rgba(56, 189, 248, 0.5);
        color: #7dd3fc;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 4px 12px;
        border-radius: 20px;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        margin-right: 8px;
        margin-bottom: 10px;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 4px 0 8px 0;
        color: #ffffff;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #cbd5e1;
        margin: 0;
        line-height: 1.5;
    }
    .pred-card-high {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.14), rgba(185, 28, 28, 0.08));
        border: 1px solid rgba(248, 113, 113, 0.45);
        border-left: 6px solid #ef4444;
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 14px;
    }
    .pred-card-low {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(4, 120, 87, 0.08));
        border: 1px solid rgba(52, 211, 153, 0.45);
        border-left: 6px solid #10b981;
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 14px;
    }
    .groq-box {
        background: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.3);
        border-radius: 14px;
        padding: 22px;
        margin-top: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Carga de modelo (.pkl) y dataset limpio (.csv)
# -----------------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    if not MODEL_PATH.exists():
        # Si no existe aún en un entorno nuevo, entrenarlo al vuelo
        import train_model

        train_model.entrenar_y_exportar()
    return joblib.load(MODEL_PATH)


@st.cache_data
def cargar_datos():
    return pd.read_csv(CLEAN_DATA_PATH)


# -----------------------------------------------------------------------------
# Integración Groq API con Detección Dinámica de Modelo Activo
# -----------------------------------------------------------------------------
def obtener_api_key_groq() -> str:
    """Obtiene GROQ_API_KEY desde st.secrets, variable de entorno o input en barra lateral."""
    key = ""
    try:
        if "GROQ_API_KEY" in st.secrets:
            key = str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass
    if not key:
        key = os.environ.get("GROQ_API_KEY", "").strip()
    return key


def detectar_modelos_activos_groq(api_key: str) -> list[str]:
    """
    Consulta dinámicamente client.models.list() en Groq API para filtrar modelos
    de texto/chat activos y ordenarlos por prioridad recomendada.
    """
    preferidos = [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "meta-llama/llama-4-maverick-17b-128e-instruct",
        "qwen/qwen3-32b",
        "deepseek-r1-distill-llama-70b",
        "gemma2-9b-it",
        "mixtral-8x7b-32768",
    ]
    excluir_tokens = ("whisper", "tts", "guard", "vision", "embed", "playai", "orpheus")

    try:
        client = Groq(api_key=api_key)
        respuesta = client.models.list()
        disponibles = []
        for m in getattr(respuesta, "data", []):
            mid = getattr(m, "id", "")
            activo = getattr(m, "active", True)
            if not mid or activo is False:
                continue
            low = mid.lower()
            if any(tok in low for tok in excluir_tokens):
                continue
            disponibles.append(mid)

        if not disponibles:
            return preferidos[:2]

        # Ordenar colocando primero los modelos preferidos que estén activos en la cuenta
        ordenados = [p for p in preferidos if p in disponibles]
        resto = sorted([d for d in disponibles if d not in ordenados])
        return ordenados + resto
    except Exception:
        return preferidos[:2]


def consultar_estrategia_groq(
    api_key: str,
    contexto: dict,
    modelo_forzado: str | None = None,
) -> tuple[str, str]:
    """
    Genera recomendaciones estratégicas y de impacto social con Groq API.
    Si un modelo falla o fue dado de baja, hace fallback dinámico al siguiente modelo activo.
    """
    client = Groq(api_key=api_key)
    modelos_activos = detectar_modelos_activos_groq(api_key)
    if modelo_forzado and modelo_forzado in modelos_activos:
        candidatos = [modelo_forzado] + [m for m in modelos_activos if m != modelo_forzado]
    else:
        candidatos = modelos_activos

    system_prompt = (
        "Eres un Asesor Estratégico Senior en Política Marítimo-Costera, Sustentabilidad Pesquera "
        "y Gobernanza de Océanos en México (CONAPESCA / SEMAR / Comunidades Costeras). "
        "Responde siempre en español claro, ejecutivo, estructurado en Markdown y orientado a "
        "impacto social, protección de ecosistemas marinos y bienestar de pescadores ribereños."
    )

    user_prompt = f"""
Analiza el siguiente escenario evaluado por nuestro modelo de Machine Learning entrenado con datos oficiales de CONAPESCA (`datos.gob.mx`, Categoría: Mar y costa):

- **Región Marítimo-Pesquera:** {contexto['region_label']}
- **Entidad Federativa:** {contexto['estado']}
- **Mes y Año de Planeación:** {contexto['mes_nombre']} ({contexto['anio']})
- **Esfuerzo Operativo Mensual Configurado:**
  - Inspecciones realizadas: {contexto['inspecciones_realizadas']}
  - Recorridos acuáticos (mar y esteros): {contexto['recorridos_acuaticos']}
  - Recorridos terrestres costeros: {contexto['recorridos_terrestres']}
  - Puntos de revisión instalados: {contexto['puntos_revision']}
  - Pláticas de prevención comunitaria: {contexto['platicas_prevencion']}

- **Resultado del Modelo Predictivo (`{contexto['modelo_ml']}`, Accuracy {contexto['accuracy_pct']}):**
  - Predicción: **{contexto['etiqueta_prediccion']}**
  - Probabilidad estimada de decomiso precautorio (producto ilegal o artes prohibidas): **{contexto['prob_decomiso']:.1%}**
  - Referencia histórica de la entidad: {contexto['hist_decomiso_rate']:.1%} de meses con decomisos y {contexto['hist_toneladas']:,.1f} toneladas retenidas acumuladas (2009–2024).

Genera una **Propuesta Estratégica Integral** dividida exactamente en estas 4 secciones breves y accionables:
1. 🎯 **Diagnóstico Operativo Marítimo-Costero:** Interpretación de la probabilidad ({contexto['prob_decomiso']:.1%}) según la región, estacionalidad de vedas y balance entre vigilancia coercitiva vs. prevención.
2. 🚤 **Estrategia de Vigilancia Inteligente (CONAPESCA + SEMAR):** 3 acciones tácticas concretas para optimizar recorridos acuáticos, puntos de revisión y trazabilidad portuaria sin criminalizar la pesca artesanal de subsistencia.
3. 🤝 **Impacto Social y Bienestar en Comunidades Costeras:** Propuestas de apoyo a cooperativas pesqueras, alternativas económicas en época de veda, educación ambiental y seguridad en el mar.
4. 📈 **Indicadores Clave de Éxito (KPIs):** 2 métricas cuantitativas para medir el impacto ambiental y socioeconómico en los próximos 6 meses.
"""

    ultimo_error = None
    for modelo_id in candidatos[:4]:
        try:
            completion = client.chat.completions.create(
                model=modelo_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.45,
                max_tokens=1100,
            )
            texto = completion.choices[0].message.content
            return texto, modelo_id
        except Exception as exc:
            ultimo_error = exc
            continue

    raise RuntimeError(f"No fue posible completar la consulta en Groq API: {ultimo_error}")


# -----------------------------------------------------------------------------
# Inicialización principal
# -----------------------------------------------------------------------------
bundle = cargar_modelo()
df = cargar_datos()

pipeline = bundle["pipeline"]
metrics = bundle["metrics"]
dataset_info = bundle["dataset_info"]
region_states = bundle["region_states"]
state_medians_list = bundle["state_medians"]
medians_lookup = {(r["region"], r["estado"]): r for r in state_medians_list}

# Banner Superior
st.markdown(
    f"""
    <div class="hero-banner">
        <span class="hero-badge">Categoría #12 • Mar y costa</span>
        <span class="hero-badge">datos.gob.mx • CONAPESCA</span>
        <span class="hero-badge">Accuracy ML: {metrics['accuracy']*100:.2f}%</span>
        <h1 class="hero-title">🌊 Sistema Predictivo de Vigilancia Pesquera y Sustentabilidad Costera</h1>
        <p class="hero-sub">
            Plataforma de inteligencia de datos entrenada con registros oficiales de <strong>CONAPESCA (2009–2024)</strong>
            para anticipar la incidencia de <strong>pesca ilegal y retenciones precautorias</strong> en litorales mexicanos,
            combinando <code>scikit-learn</code> + <strong>Groq API</strong> para diseñar políticas públicas con enfoque social.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Barra Lateral: Simulador de Variables de Entrada (X) + Configuración Groq
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("🎛️ Parámetros Operativos (X)")
    st.caption("Ajusta las 9 variables de entrada del modelo predictivo:")

    regiones_ordenadas = [
        r for r in ["pacifico norte", "golfo de mexico y mar caribe", "pacifico sur", "aguas interiores"]
        if r in region_states
    ]
    region_sel = st.selectbox(
        "1. Región Marítimo-Pesquera",
        options=regiones_ordenadas,
        format_func=lambda r: REGIONES_LABEL.get(r, r.title()),
        index=0,
    )

    estados_disponibles = region_states.get(region_sel, sorted(df["estado"].unique()))
    default_idx = estados_disponibles.index("Sinaloa") if "Sinaloa" in estados_disponibles else 0
    estado_sel = st.selectbox(
        "2. Entidad Federativa Costera / Interior",
        options=estados_disponibles,
        index=default_idx,
    )

    # Valores históricos medianos del estado seleccionado como guía realista
    med = medians_lookup.get(
        (region_sel, estado_sel),
        {
            "inspecciones_realizadas": 25,
            "recorridos_acuaticos": 8,
            "recorridos_terrestres": 35,
            "puntos_revision": 10,
            "platicas_prevencion": 5,
        },
    )

    col_m, col_a = st.columns(2)
    with col_m:
        mes_sel = st.selectbox(
            "3. Mes",
            options=list(MESES_ES.keys()),
            format_func=lambda m: MESES_ES[m],
            index=4,  # Mayo (época frecuente de veda)
        )
    with col_a:
        anio_sel = st.number_input(
            "4. Año Operativo",
            min_value=2009,
            max_value=2030,
            value=2025,
            step=1,
        )

    st.markdown("---")
    st.subheader("🚤 Despliegue Mensual Planeado")

    inspecciones_sel = st.slider(
        "5. Inspecciones Realizadas (actas/verificaciones)",
        min_value=0,
        max_value=400,
        value=int(min(400, max(1, med["inspecciones_realizadas"]))),
    )
    rec_acuaticos_sel = st.slider(
        "6. Recorridos Acuáticos (patrullaje marino/estero)",
        min_value=0,
        max_value=200,
        value=int(min(200, med["recorridos_acuaticos"])),
    )
    rec_terrestres_sel = st.slider(
        "7. Recorridos Terrestres Costeros",
        min_value=0,
        max_value=350,
        value=int(min(350, med["recorridos_terrestres"])),
    )
    puntos_rev_sel = st.slider(
        "8. Puntos de Revisión y Control Carreteros/Muelles",
        min_value=0,
        max_value=200,
        value=int(min(200, med["puntos_revision"])),
    )
    platicas_sel = st.slider(
        "9. Pláticas de Prevención con Cooperativas",
        min_value=0,
        max_value=150,
        value=int(min(150, med["platicas_prevencion"])),
    )

    st.markdown("---")
    st.subheader("🤖 Configuración Groq API")
    secret_key = obtener_api_key_groq()
    if secret_key:
        st.success("Clave `GROQ_API_KEY` detectada automáticamente.")
        groq_api_key = secret_key
    else:
        groq_api_key = st.text_input(
            "Ingresa tu GROQ_API_KEY",
            type="password",
            placeholder="gsk_...",
            help="En Streamlit Cloud se lee automáticamente desde st.secrets['GROQ_API_KEY'].",
        ).strip()

    if groq_api_key:
        modelos_detectados = detectar_modelos_activos_groq(groq_api_key)
        modelo_groq_sel = st.selectbox(
            "Modelo Groq Activo (Detección Dinámica)",
            options=modelos_detectados,
            index=0,
            help="Lista obtenida dinámicamente consultando client.models.list() en Groq API.",
        )
    else:
        modelo_groq_sel = None
        st.info("Configura `GROQ_API_KEY` para activar el asesor estratégico con IA.")

# -----------------------------------------------------------------------------
# Tarjetas de Métricas Globales (st.metric)
# -----------------------------------------------------------------------------
total_kg_retenidos = df["ret_producto_kgs"].sum()
total_ton_retenidas = total_kg_retenidos / 1000.0
total_inspecciones = int(df["inspecciones_realizadas"].sum())

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric(
    label="🎯 Precisión del Modelo (Accuracy)",
    value=f"{metrics['accuracy']*100:.2f}%",
    delta=f"+{(metrics['accuracy']-0.80)*100:.2f}% vs meta (80%)",
)
kpi2.metric(
    label="📈 Área Bajo la Curva (ROC-AUC)",
    value=f"{metrics['roc_auc']:.4f}",
    delta=f"F1-Score: {metrics['f1_score']*100:.1f}%",
)
kpi3.metric(
    label="📋 Operativos Estatales-Mensuales",
    value=f"{len(df):,}",
    delta="85,969 registros crudos CONAPESCA",
)
kpi4.metric(
    label="⚖️ Producto Pesquero Retenido (2009–2024)",
    value=f"{total_ton_retenidas:,.0f} ton",
    delta=f"{total_inspecciones:,} inspecciones",
)

# -----------------------------------------------------------------------------
# Ejecución de Predicción en Vivo (predict & predict_proba)
# -----------------------------------------------------------------------------
entrada_usuario = pd.DataFrame(
    [
        {
            "region": region_sel,
            "estado": estado_sel,
            "mes_num": int(mes_sel),
            "anio": int(anio_sel),
            "inspecciones_realizadas": float(inspecciones_sel),
            "recorridos_acuaticos": float(rec_acuaticos_sel),
            "recorridos_terrestres": float(rec_terrestres_sel),
            "puntos_revision": float(puntos_rev_sel),
            "platicas_prevencion": float(platicas_sel),
        }
    ]
)

pred_clase = int(pipeline.predict(entrada_usuario)[0])
probs = pipeline.predict_proba(entrada_usuario)[0]
prob_sin_decomiso = float(probs[0])
prob_con_decomiso = float(probs[1])

df_estado = df[df["estado"] == estado_sel]
hist_rate_estado = float(df_estado["incidencia_decomiso_pesquero"].mean()) if len(df_estado) else 0.0
hist_ton_estado = float(df_estado["ret_producto_kgs"].sum() / 1000.0) if len(df_estado) else 0.0

# -----------------------------------------------------------------------------
# Pestañas del Dashboard
# -----------------------------------------------------------------------------
tab_pred, tab_eda, tab_ml = st.tabs(
    [
        "🔮 Predicción ML + Estrategia Groq IA",
        "📊 Exploración de Datos Costeros (CONAPESCA)",
        "🧠 Desempeño del Modelo y Metadatos",
    ]
)

# =============================================================================
# TAB 1: Predicción en Vivo + Recomendaciones Estratégicas Groq API
# =============================================================================
with tab_pred:
    col_izq, col_der = st.columns([1.15, 1.0])

    with col_izq:
        st.subheader("🔍 Resultado Predictivo del Operativo")
        if pred_clase == 1:
            etiqueta_pred = "ALTA PROBABILIDAD DE DECOMISO / PESCA ILEGAL DETECTADA"
            st.markdown(
                f"""
                <div class="pred-card-high">
                    <h3 style="margin:0 0 6px 0; color:#fca5a5;">🚨 Alerta Operativa: Detección Probable de Pesca Ilegal</h3>
                    <p style="margin:0; font-size:0.95rem;">
                        Para <strong>{estado_sel}</strong> ({MESES_ES[mes_sel]} {anio_sel}), el modelo estima una
                        probabilidad de <strong>{prob_con_decomiso*100:.1f}%</strong> de registrar retenciones precautorias
                        de producto pesquero en veda/sin permiso o artes de pesca prohibidas.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            etiqueta_pred = "BAJA INCIDENCIA DE DECOMISO (OPERATIVO SIN RETENCIONES)"
            st.markdown(
                f"""
                <div class="pred-card-low">
                    <h3 style="margin:0 0 6px 0; color:#6ee7b7;">✅ Escenario de Baja Incidencia de Retenciones</h3>
                    <p style="margin:0; font-size:0.95rem;">
                        Para <strong>{estado_sel}</strong> ({MESES_ES[mes_sel]} {anio_sel}), el modelo estima una
                        probabilidad de <strong>{prob_sin_decomiso*100:.1f}%</strong> de concluir el mes sin necesidad de
                        decomisos precautorios (probabilidad de decomiso: <strong>{prob_con_decomiso*100:.1f}%</strong>).
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        m1, m2, m3 = st.columns(3)
        m1.metric("Prob. Retención / Decomiso", f"{prob_con_decomiso*100:.1f}%")
        m2.metric("Prob. Sin Decomiso", f"{prob_sin_decomiso*100:.1f}%")
        m3.metric(
            f"Promedio Histórico ({estado_sel})",
            f"{hist_rate_estado*100:.1f}%",
            delta=f"{(prob_con_decomiso - hist_rate_estado)*100:+.1f}% vs histórico",
            delta_color="inverse",
        )

        # Gráfica de barras horizontales con predict_proba()
        df_proba = pd.DataFrame(
            {
                "Escenario": [
                    "Con Retención Precautoria (Decomiso)",
                    "Sin Retención Precautoria",
                ],
                "Probabilidad (%)": [
                    round(prob_con_decomiso * 100, 2),
                    round(prob_sin_decomiso * 100, 2),
                ],
                "Color": ["#ef4444", "#10b981"],
            }
        )
        chart_proba = (
            alt.Chart(df_proba)
            .mark_bar(cornerRadiusEnd=6, height=34)
            .encode(
                x=alt.X("Probabilidad (%):Q", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("Escenario:N", sort=None, title=None),
                color=alt.Color("Color:N", scale=None, legend=None),
                tooltip=["Escenario", "Probabilidad (%)"],
            )
            .properties(height=130, title="Distribución de Probabilidad del Modelo (predict_proba)")
        )
        st.altair_chart(chart_proba, width="stretch")

    with col_der:
        st.subheader("📈 Sensibilidad Estacional en la Entidad (Ene–Dic)")
        st.caption(
            f"Simulación de probabilidad de decomiso en **{estado_sel}** a lo largo de los 12 meses manteniendo fijo el operativo actual:"
        )
        filas_meses = []
        for m_num, m_nom in MESES_ES.items():
            fila = entrada_usuario.iloc[0].to_dict()
            fila["mes_num"] = m_num
            filas_meses.append(fila)
        df_sim_meses = pd.DataFrame(filas_meses)
        probs_meses = pipeline.predict_proba(df_sim_meses)[:, 1] * 100.0
        df_curva = pd.DataFrame(
            {
                "Mes_Num": list(MESES_ES.keys()),
                "Mes": [MESES_ES[k][:3] for k in MESES_ES.keys()],
                "Probabilidad (%)": np.round(probs_meses, 2),
                "Seleccionado": [
                    "Mes Actual" if k == mes_sel else "Otros Meses" for k in MESES_ES.keys()
                ],
            }
        )
        line_chart = (
            alt.Chart(df_curva)
            .mark_line(point=alt.OverlayMarkDef(size=85, filled=True), strokeWidth=3, color="#38bdf8")
            .encode(
                x=alt.X("Mes:N", sort=list(df_curva["Mes"]), title="Mes del Año"),
                y=alt.Y("Probabilidad (%):Q", scale=alt.Scale(domain=[0, 100])),
                tooltip=["Mes", "Probabilidad (%)"],
            )
            .properties(height=255)
        )
        st.altair_chart(line_chart, width="stretch")

    st.markdown("---")
    st.subheader("🤖 Asesor Estratégico e Impacto Social con Groq API")
    st.caption(
        "Genera recomendaciones tácticas de vigilancia marítima y desarrollo comunitario costero "
        "utilizando detección dinámica del modelo LLM activo en Groq."
    )

    btn_groq = st.button(
        "✨ Generar Propuesta Estratégica y de Impacto Social con Groq IA",
        type="primary",
        width="stretch",
    )

    if btn_groq:
        if not groq_api_key:
            st.warning(
                "⚠️ Para generar la propuesta en vivo, ingresa tu `GROQ_API_KEY` en la barra lateral "
                "o configúrala en `.streamlit/secrets.toml` (`GROQ_API_KEY = 'gsk_...'`)."
            )
        else:
            contexto_ia = {
                "region_label": REGIONES_LABEL.get(region_sel, region_sel),
                "estado": estado_sel,
                "mes_nombre": MESES_ES[mes_sel],
                "anio": anio_sel,
                "inspecciones_realizadas": inspecciones_sel,
                "recorridos_acuaticos": rec_acuaticos_sel,
                "recorridos_terrestres": rec_terrestres_sel,
                "puntos_revision": puntos_rev_sel,
                "platicas_prevencion": platicas_sel,
                "modelo_ml": metrics["best_model_name"],
                "accuracy_pct": f"{metrics['accuracy']*100:.2f}%",
                "etiqueta_prediccion": etiqueta_pred,
                "prob_decomiso": prob_con_decomiso,
                "hist_decomiso_rate": hist_rate_estado,
                "hist_toneladas": hist_ton_estado,
            }
            with st.spinner("Consultando modelo activo en Groq API y diseñando estrategia marítimo-costera..."):
                try:
                    propuesta_md, modelo_usado = consultar_estrategia_groq(
                        api_key=groq_api_key,
                        contexto=contexto_ia,
                        modelo_forzado=modelo_groq_sel,
                    )
                    st.session_state["ultima_propuesta_groq"] = propuesta_md
                    st.session_state["ultimo_modelo_groq"] = modelo_usado
                except Exception as err:
                    st.error(f"Error al consultar Groq API: {err}")

    if "ultima_propuesta_groq" in st.session_state:
        st.success(
            f"✅ Respuesta generada dinámicamente con Groq API • Modelo activo utilizado: "
            f"`{st.session_state.get('ultimo_modelo_groq', '')}`"
        )
        st.markdown(
            '<div class="groq-box">' + st.session_state["ultima_propuesta_groq"] + "</div>",
            unsafe_allow_html=True,
        )

# =============================================================================
# TAB 2: Exploración Histórica de Datos Abiertos (CONAPESCA 2009-2024)
# =============================================================================
with tab_eda:
    st.subheader("📊 Panorama Nacional de Vigilancia Marítima y Costera (2009–2024)")
    c1, c2 = st.columns(2)

    with c1:
        # Top 12 entidades por tasa de meses con retenciones precautorias
        df_top_estados = (
            df.groupby(["estado", "region"], as_index=False)
            .agg(
                tasa_decomiso=("incidencia_decomiso_pesquero", "mean"),
                toneladas=("ret_producto_kgs", lambda s: s.sum() / 1000.0),
                inspecciones=("inspecciones_realizadas", "sum"),
            )
            .sort_values("tasa_decomiso", ascending=False)
            .head(12)
        )
        df_top_estados["Tasa (%)"] = (df_top_estados["tasa_decomiso"] * 100).round(1)
        df_top_estados["Toneladas Retenidas"] = df_top_estados["toneladas"].round(1)

        chart_estados = (
            alt.Chart(df_top_estados)
            .mark_bar(cornerRadiusEnd=5)
            .encode(
                x=alt.X("Tasa (%):Q", title="% de Meses con Decomiso Pesquero"),
                y=alt.Y("estado:N", sort="-x", title="Entidad Federativa"),
                color=alt.Color("region:N", title="Región"),
                tooltip=["estado", "region", "Tasa (%)", "Toneladas Retenidas", "inspecciones"],
            )
            .properties(height=360, title="Top 12 Entidades con Mayor Incidencia de Decomisos")
        )
        st.altair_chart(chart_estados, width="stretch")

    with c2:
        # Evolución anual de operativos y recorridos acuáticos vs decomisos
        df_anual = (
            df.groupby("anio", as_index=False)
            .agg(
                Inspecciones=("inspecciones_realizadas", "sum"),
                Recorridos_Acuaticos=("recorridos_acuaticos", "sum"),
                Artes_Pesca_Retenidas=("ret_artes_pesca", "sum"),
            )
        )
        df_anual_melt = df_anual.melt(
            id_vars=["anio"],
            value_vars=["Inspecciones", "Recorridos_Acuaticos", "Artes_Pesca_Retenidas"],
            var_name="Indicador",
            value_name="Cantidad",
        )
        chart_anual = (
            alt.Chart(df_anual_melt)
            .mark_line(point=True, strokeWidth=2.5)
            .encode(
                x=alt.X("anio:O", title="Año"),
                y=alt.Y("Cantidad:Q", title="Total Anual Nacional"),
                color=alt.Color("Indicador:N", title="Métrica"),
                tooltip=["anio", "Indicador", "Cantidad"],
            )
            .properties(height=360, title="Evolución Histórica Anual de Vigilancia y Retenciones (2009–2024)")
        )
        st.altair_chart(chart_anual, width="stretch")

    st.markdown("#### 🗂️ Muestra del Dataset Oficial Limpio (`pandas`)")
    df_sample = df.sort_values(["anio", "mes_num"], ascending=[False, True])[
        [
            "anio",
            "mes",
            "region",
            "estado",
            "inspecciones_realizadas",
            "recorridos_acuaticos",
            "recorridos_terrestres",
            "puntos_revision",
            "platicas_prevencion",
            "ret_producto_kgs",
            "ret_artes_pesca",
            "incidencia_decomiso_pesquero",
        ]
    ]
    st.dataframe(
        df_sample,
        width="stretch",
        height=280,
    )

# =============================================================================
# TAB 3: Desempeño Técnico del Modelo (scikit-learn) y Ficha de Datos Abiertos
# =============================================================================
with tab_ml:
    col_imp, col_cm = st.columns([1.2, 1.0])

    with col_imp:
        st.subheader("🔑 Importancia de Variables de Entrada (X)")
        df_imp = pd.DataFrame(bundle["feature_importances"])
        df_imp["Importancia (%)"] = (df_imp["importance"] / df_imp["importance"].sum() * 100).round(2)
        chart_imp = (
            alt.Chart(df_imp)
            .mark_bar(cornerRadiusEnd=5, color="#8b5cf6")
            .encode(
                x=alt.X("Importancia (%):Q", title="Peso Relativo en la Predicción (%)"),
                y=alt.Y("label:N", sort="-x", title=None),
                tooltip=["label", "Importancia (%)"],
            )
            .properties(height=310, title="Importancia por Permutación en Conjunto de Prueba")
        )
        st.altair_chart(chart_imp, width="stretch")

    with col_cm:
        st.subheader("🧪 Evaluación en Test Set (20% Estratificado)")
        cm = metrics["confusion_matrix"]
        df_cm = pd.DataFrame(
            cm,
            index=["Real: 0 (Sin Decomiso)", "Real: 1 (Con Decomiso)"],
            columns=["Pred: 0 (Sin Decomiso)", "Pred: 1 (Con Decomiso)"],
        )
        st.table(df_cm)
        st.markdown(
            f"""
            - **Algoritmo Seleccionado:** `{metrics['best_model_name']}` (`scikit-learn`)
            - **Accuracy Score:** `{metrics['accuracy']*100:.2f}%` *(Requisito mínimo: ≥ 80%)*
            - **Precision:** `{metrics['precision']*100:.2f}%` | **Recall:** `{metrics['recall']*100:.2f}%`
            - **F1-Score:** `{metrics['f1_score']*100:.2f}%` | **ROC-AUC:** `{metrics['roc_auc']:.4f}`
            - **Partición:** `{metrics['train_rows']:,}` entrenamiento / `{metrics['test_rows']:,}` prueba
            """
        )

    st.markdown("---")
    st.subheader("🏛️ Ficha Técnica de Datos Abiertos Oficiales")
    st.markdown(
        f"""
        - **Categoría Oficial Asignada:** `#{dataset_info['categoria_id']} - {dataset_info['categoria_nombre']}`
        - **Conjunto de Datos:** *{dataset_info['titulo_dataset']}*
        - **Institución Publicadora:** {dataset_info['institucion']}
        - **Fuente Oficial:** [{dataset_info['portal_url']}]({dataset_info['portal_url']})
        - **Variables de Entrada ($X$, 9 columnas):** `region`, `estado`, `mes_num`, `anio`, `inspecciones_realizadas`, `recorridos_acuaticos`, `recorridos_terrestres`, `puntos_revision`, `platicas_prevencion`.
        - **Variable Objetivo ($y$):** `incidencia_decomiso_pesquero` (`1` = Retención precautoria de producto pesquero ilegal o artes prohibidas en el operativo mensual; `0` = Sin decomisos).
        """
    )
