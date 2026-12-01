import io
import json
import re
import unicodedata
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from groq import Groq

# -----------------------------------------------------------------------------
# CONFIGURACIÓN GENERAL DE LA PÁGINA
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Pipeline de Preprocesamiento, EDA y Asistente LLM (Groq)",
    page_icon="🧹",
    layout="wide",
)

st.title("🧹 Preprocesamiento, Limpieza, Outliers, EDA y Asistente LLM")
st.markdown(
    "Carga archivos CSV o Excel con la estructura del registro académico (`experto.csv`) "
    "para ejecutar limpieza de texto/tipos, imputación de faltantes, detección y ajuste de valores "
    "atípicos, análisis exploratorio interactivo y generación/chat de hallazgos mediante **Groq API**."
)

# -----------------------------------------------------------------------------
# UTILIDADES DE LIMPIEZA Y PREPROCESAMIENTO
# -----------------------------------------------------------------------------
EXPECTED_COLUMNS = [
    "id_estudiante",
    "facultad",
    "horario_estudio",
    "participacion_clase",
    "asistencia_pct",
    "horas_biblioteca_virtual",
    "clics_material_extra",
    "uso_tutorias",
    "nota_corte1",
    "nota_corte2",
    "nota_final",
    "comentario_retro",
]

SPANISH_NUMBERS = {
    "cero": 0.0,
    "uno": 1.0,
    "dos": 2.0,
    "tres": 3.0,
    "cuatro": 4.0,
    "cinco": 5.0,
    "seis": 6.0,
    "siete": 7.0,
    "ocho": 8.0,
    "nueve": 9.0,
    "diez": 10.0,
}


def normalize_text_token(val: str) -> str:
    txt = str(val).strip().lower()
    txt = "".join(
        c for c in unicodedata.normalize("NFD", txt) if unicodedata.category(c) != "Mn"
    )
    txt = re.sub(r"[^a-z0-9.,\s-]", "", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def parse_spanish_numeric(val):
    """Convierte valores numéricos o escritos en texto (ej. 'Cuatro punto cinco', 'Tres') a float."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)

    raw = str(val).strip()
    if raw == "" or raw.lower() in {"nan", "none", "null", "na", "n/a", "-"}:
        return np.nan

    direct = raw.replace(",", ".")
    try:
        return float(direct)
    except ValueError:
        pass

    norm = normalize_text_token(raw).replace(",", ".")
    for sep in [" punto ", " coma ", "."]:
        if sep in norm:
            parts = [p.strip() for p in norm.split(sep) if p.strip()]
            if len(parts) == 2 and parts[0] in SPANISH_NUMBERS and parts[1] in SPANISH_NUMBERS:
                entero = SPANISH_NUMBERS[parts[0]]
                decimal = SPANISH_NUMBERS[parts[1]]
                return float(f"{int(entero)}.{int(decimal)}")

    if norm in SPANISH_NUMBERS:
        return SPANISH_NUMBERS[norm]

    return np.nan


def detect_outliers_mask(series: pd.Series, method: str, threshold: float) -> tuple[pd.Series, float, float]:
    """Devuelve máscara booleana de atípicos y límites inferior/superior."""
    clean_s = series.dropna()
    if clean_s.empty:
        return pd.Series(False, index=series.index), np.nan, np.nan

    if method == "IQR (Rango Intercuartílico)":
        q1 = clean_s.quantile(0.25)
        q3 = clean_s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
        mask = (series < lower) | (series > upper)
        return mask.fillna(False), float(lower), float(upper)

    elif method == "Z-Score (Desviación Estándar)":
        mean = clean_s.mean()
        std = clean_s.std(ddof=1)
        if std == 0 or np.isnan(std):
            return pd.Series(False, index=series.index), mean, mean
        lower = mean - threshold * std
        upper = mean + threshold * std
        z_scores = (series - mean).abs() / std
        mask = z_scores > threshold
        return mask.fillna(False), float(lower), float(upper)

    elif method == "Z-Score Modificado (MAD)":
        median = clean_s.median()
        mad = (clean_s - median).abs().median()
        if mad == 0 or np.isnan(mad):
            return pd.Series(False, index=series.index), median, median
        lower = median - (threshold * mad / 0.6745)
        upper = median + (threshold * mad / 0.6745)
        mod_z = 0.6745 * (series - median).abs() / mad
        mask = mod_z > threshold
        return mask.fillna(False), float(lower), float(upper)

    else:  # Percentiles
        low_pct = max(0.0, min(49.0, threshold))
        high_pct = 100.0 - low_pct
        lower = clean_s.quantile(low_pct / 100.0)
        upper = clean_s.quantile(high_pct / 100.0)
        mask = (series < lower) | (series > upper)
        return mask.fillna(False), float(lower), float(upper)


def generate_sample_dataset(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Genera un dataset de respaldo con la estructura y anomalías realistas de experto.csv."""
    rng = np.random.default_rng(seed)
    ids = [f"E{i+1:03d}" for i in range(n)]
    facultad = rng.choice(["Salud", "Ingeniería", "Matemáticas", "Humanidades"], size=n)
    horario = rng.choice(["Mañana", "Tarde", "Noche"], size=n, p=[0.4, 0.36, 0.24])
    participacion = rng.choice(["Alta", "Media", "Baja", "Nula"], size=n, p=[0.26, 0.35, 0.20, 0.19])
    asistencia = np.round(rng.normal(77.5, 11.5, size=n).clip(42.0, 100.0), 1)
    horas_bib = np.round(rng.gamma(2.5, 4.0, size=n).clip(0.0, 26.0), 1).astype(object)
    null_idx = rng.choice(n, size=max(1, int(n * 0.05)), replace=False)
    horas_bib[null_idx] = np.nan

    clics = np.round(rng.normal(19.5, 9.5, size=n).clip(0.0, 50.0), 0)
    tutorias = rng.choice(["No", "Sí"], size=n, p=[0.65, 0.35])

    nota1_num = np.round(rng.normal(3.5, 0.9, size=n).clip(1.3, 5.0), 1)
    nota2 = np.round((nota1_num + rng.normal(0.0, 0.5, size=n)).clip(1.3, 5.0), 1)
    nota_final = np.round(((nota1_num + nota2) / 2.0 + rng.normal(0.0, 0.15, size=n)).clip(1.5, 5.0), 1)

    nota1_obj = nota1_num.astype(object)
    if n >= 3:
        nota1_obj[0] = "Cuatro punto cinco"
        nota1_obj[1] = "Tres"
        nota1_obj[2] = "Dos punto cinco"

    comentarios = rng.choice(
        [
            "Me pareció una materia exigente pero justa en la evaluación.",
            "El material complementario fue muy útil para reforzar lo visto en clase.",
            "El profesor estuvo siempre disponible para resolver dudas.",
            "No tuve buen acceso a internet en mi casa durante buena parte del semestre.",
            "El tiempo se me quedó corto entre el trabajo y las lecturas de la materia.",
            "Sentí que el ritmo de la materia fue adecuado para mí.",
        ],
        size=n,
    )

    return pd.DataFrame(
        {
            "id_estudiante": ids,
            "facultad": facultad,
            "horario_estudio": horario,
            "participacion_clase": participacion,
            "asistencia_pct": asistencia,
            "horas_biblioteca_virtual": pd.to_numeric(horas_bib, errors="coerce"),
            "clics_material_extra": clics,
            "uso_tutorias": tutorias,
            "nota_corte1": nota1_obj,
            "nota_corte2": nota2,
            "nota_final": nota_final,
            "comentario_retro": comentarios,
        }
    )


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        raw_bytes = uploaded_file.getvalue()
        text_sample = raw_bytes.decode("utf-8", errors="replace")[:2048]
        sep = ";" if text_sample.count(";") > text_sample.count(",") else ","
        return pd.read_csv(io.BytesIO(raw_bytes), sep=sep)
    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    else:
        raise ValueError("Formato no soportado. Sube un archivo .csv, .xlsx o .xls.")


def fetch_groq_models(api_key: str) -> list[str]:
    """Consulta los modelos disponibles en la cuenta de Groq del usuario."""
    try:
        client = Groq(api_key=api_key)
        models_resp = client.models.list()
        ids = sorted([m.id for m in models_resp.data if getattr(m, "id", None)])
        return ids
    except Exception:
        return []


def build_eda_context(
    df_raw: pd.DataFrame,
    df_eda: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    logs_preproceso: list[str],
    imputed_summary: list[str],
    outlier_report: list[dict],
    pass_threshold: float,
) -> str:
    """Construye un resumen estructurado y compacto del EDA actual para inyectar al LLM."""
    lines = [
        "=== CONTEXTO DEL ANÁLISIS EXPLORATORIO DE DATOS (EDA) ===",
        f"- Dimensiones originales: {df_raw.shape[0]} filas x {df_raw.shape[1]} columnas.",
        f"- Dimensiones activas (tras filtros y preproceso): {df_eda.shape[0]} filas x {df_eda.shape[1]} columnas.",
        f"- Umbral de aprobación definido: {pass_threshold:.2f} / 5.00.",
    ]

    if "nota_final" in df_eda.columns and len(df_eda) > 0 and pd.api.types.is_numeric_dtype(df_eda["nota_final"]):
        pass_rate = (df_eda["nota_final"] >= pass_threshold).mean() * 100
        lines.append(
            f"- Rendimiento global en nota_final: media={df_eda['nota_final'].mean():.3f}, "
            f"mediana={df_eda['nota_final'].median():.3f}, std={df_eda['nota_final'].std():.3f}, "
            f"tasa_aprobacion={pass_rate:.2f}%."
        )

    lines.append("
--- Bitácora de Preprocesamiento e Imputación ---")
    all_prep = logs_preproceso + imputed_summary
    lines.extend([f"* {item}" for item in all_prep] if all_prep else ["* Sin transformaciones adicionales."])

    if outlier_report:
        lines.append("
--- Resumen de Detección/Ajuste de Atípicos ---")
        for r in outlier_report:
            lines.append(
                f"* {r['Columna']}: {r['Atípicos Detectados']} atípicos ({r['% del Total']}%), "
                f"límites=[{r['Límite Inferior']}, {r['Límite Superior']}]."
            )

    if numeric_cols and len(df_eda) > 0:
        lines.append("
--- Estadísticas Descriptivas Numéricas ---")
        desc = df_eda[numeric_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(3)
        lines.append(desc.to_string())

        if len(numeric_cols) >= 2:
            lines.append("
--- Matriz de Correlación de Pearson ---")
            corr = df_eda[numeric_cols].corr().round(3)
            lines.append(corr.to_string())

    if categorical_cols and len(df_eda) > 0:
        lines.append("
--- Resumen por Variables Categóricas ---")
        for c in categorical_cols:
            if c in df_eda.columns:
                counts = df_eda[c].value_counts(dropna=False).to_dict()
                if "nota_final" in df_eda.columns and pd.api.types.is_numeric_dtype(df_eda["nota_final"]):
                    means = df_eda.groupby(c)["nota_final"].mean().round(3).to_dict()
                    lines.append(f"* {c}: conteos={counts} | promedio_nota_final={means}")
                else:
                    lines.append(f"* {c}: conteos={counts}")

    if "comentario_retro" in df_eda.columns and len(df_eda) > 0:
        top_comments = df_eda["comentario_retro"].dropna().value_counts().head(8).to_dict()
        lines.append("
--- Comentarios de Retroalimentación Más Frecuentes ---")
        for txt, cnt in top_comments.items():
            lines.append(f"* ({cnt}x) {txt}")

    return "
".join(lines)


# -----------------------------------------------------------------------------
# 0. CONFIGURACIÓN DE GROQ API KEY Y MODELO GOOGLE GEMMA
# -----------------------------------------------------------------------------
st.sidebar.header("🤖 0. Configuración LLM (Groq API)")
groq_api_key = st.sidebar.text_input(
    "Ingresa tu Groq API Key",
    type="password",
    placeholder="gsk_...",
    help="Obtén tu clave gratuita en https://console.groq.com/keys",
)

# Modelos de Google (Gemma) disponibles en Groq + opción de detección dinámica
GOOGLE_GROQ_MODELS = [
    "gemma2-9b-it",
    "gemma-7b-it",
]

available_models = list(GOOGLE_GROQ_MODELS)
if groq_api_key.strip():
    fetched = fetch_groq_models(groq_api_key.strip())
    if fetched:
        # Priorizar modelos de Google (gemma) al principio de la lista
        gemma_first = [m for m in fetched if "gemma" in m.lower()]
        others = [m for m in fetched if "gemma" not in m.lower()]
        available_models = gemma_first + others if gemma_first else fetched

selected_model = st.sidebar.selectbox(
    "Modelo LLM (Google Gemma en Groq)",
    options=available_models,
    index=0,
    help="Por defecto selecciona el modelo de Google Gemma disponible en Groq.",
)

custom_model_id = st.sidebar.text_input(
    "O escribe un ID de modelo específico (opcional)",
    value="",
    placeholder="Ej. gemma2-9b-it",
)
active_llm_model = custom_model_id.strip() if custom_model_id.strip() else selected_model

llm_temperature = st.sidebar.slider(
    "Temperatura del modelo (creatividad)",
    min_value=0.0,
    max_value=1.0,
    value=0.2,
    step=0.05,
)

# -----------------------------------------------------------------------------
# 1. CARGA DE ARCHIVO (ARRASTRAR Y SOLTAR / BOTÓN)
# -----------------------------------------------------------------------------
st.sidebar.header("📂 1. Carga de Datos")
uploaded_file = st.sidebar.file_uploader(
    "Arrastra tu archivo aquí o haz clic para seleccionarlo",
    type=["csv", "xlsx", "xls"],
    help="Se espera un archivo con las 12 columnas de experto.csv (o estructura compatible).",
)

use_demo = st.sidebar.checkbox(
    "Usar dataset de demostración (estructura experto.csv)",
    value=(uploaded_file is None),
)

if uploaded_file is not None:
    try:
        df_raw = load_uploaded_file(uploaded_file)
        source_label = f"Archivo cargado: `{uploaded_file.name}`"
    except Exception as e:
        st.error(f"Error al leer el archivo: {e}")
        st.stop()
elif use_demo:
    df_raw = generate_sample_dataset(200, 42)
    source_label = "Dataset de demostración (estructura idéntica a `experto.csv`, 200 registros × 12 columnas)"
else:
    st.info("⬆️ Arrastra o selecciona un archivo CSV/Excel en el panel izquierdo para comenzar.")
    st.stop()

st.caption(f"Fuente activa: {source_label} | Dimensiones originales: **{df_raw.shape[0]} filas × {df_raw.shape[1]} columnas**")

missing_cols = [c for c in EXPECTED_COLUMNS if c not in df_raw.columns]
extra_cols = [c for c in df_raw.columns if c not in EXPECTED_COLUMNS]

if missing_cols:
    st.warning(
        f"⚠️ El archivo cargado no contiene todas las columnas estándar de `experto.csv`. "
        f"Columnas faltantes: **{', '.join(missing_cols)}**. El pipeline se adaptará dinámicamente."
    )
if extra_cols:
    st.info(f"ℹ️ Columnas adicionales detectadas: {', '.join(extra_cols)}")

# -----------------------------------------------------------------------------
# 2. CONTROLES DE PREPROCESAMIENTO, LIMPIEZA, IMPUTACIÓN Y OUTLIERS
# -----------------------------------------------------------------------------
st.sidebar.header("🛠️ 2. Limpieza y Preparación")

convert_text_nums = st.sidebar.checkbox(
    "Convertir números escritos en texto a numérico (ej. 'Cuatro punto cinco' → 4.5)",
    value=True,
)
clean_strings = st.sidebar.checkbox(
    "Normalizar espacios y capitalización en texto/categorías",
    value=True,
)
drop_duplicates = st.sidebar.checkbox(
    "Eliminar filas duplicadas",
    value=True,
)
verify_domain_bounds = st.sidebar.checkbox(
    "Ajustar valores fuera de dominio lógico (Notas [0, 5], Asistencia [0, 100])",
    value=True,
)

df_clean = df_raw.copy()
logs_preproceso = []

if drop_duplicates:
    dup_count = int(df_clean.duplicated().sum())
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)
    logs_preproceso.append(f"Duplicados eliminados: {dup_count} filas.")

if clean_strings:
    obj_cols_init = df_clean.select_dtypes(include=["object"]).columns.tolist()
    for col in obj_cols_init:
        df_clean[col] = df_clean[col].apply(
            lambda x: re.sub(r"\s+", " ", str(x).strip()) if pd.notna(x) else x
        )
    logs_preproceso.append("Espacios innecesarios normalizados en columnas de texto.")

converted_details = []
if convert_text_nums:
    candidate_numeric_cols = [
        c
        for c in ["asistencia_pct", "horas_biblioteca_virtual", "clics_material_extra", "nota_corte1", "nota_corte2", "nota_final"]
        if c in df_clean.columns
    ]
    for col in candidate_numeric_cols:
        if df_clean[col].dtype == "object":
            before_non_num = df_clean[col][pd.to_numeric(df_clean[col], errors="coerce").isna() & df_clean[col].notna()]
            df_clean[col] = df_clean[col].apply(parse_spanish_numeric)
            if len(before_non_num) > 0:
                converted_details.append(f"`{col}` ({len(before_non_num)} valores textuales convertidos)")

if converted_details:
    logs_preproceso.append("Conversión texto → número aplicada en: " + ", ".join(converted_details) + ".")

all_cols = list(df_clean.columns)
st.sidebar.header("📋 3. Selección de Columnas")
selected_cols = st.sidebar.multiselect(
    "Columnas activas para análisis y exportación",
    options=all_cols,
    default=all_cols,
)

if not selected_cols:
    st.error("Debes seleccionar al menos una columna para continuar.")
    st.stop()

df_work = df_clean[selected_cols].copy()

numeric_cols = df_work.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in df_work.columns if c not in numeric_cols and c not in {"id_estudiante", "comentario_retro"}]

# -----------------------------------------------------------------------------
# 4. IMPUTACIÓN DE VALORES FALTANTES
# -----------------------------------------------------------------------------
st.sidebar.header("🩹 4. Imputación de Faltantes")
cols_with_nulls = [c for c in df_work.columns if df_work[c].isna().sum() > 0]

num_impute_strategy = st.sidebar.selectbox(
    "Estrategia de imputación numérica",
    options=[
        "Mediana (robusta a outliers)",
        "Media (promedio)",
        "Valor constante personalizado",
        "Interpolación lineal",
        "Eliminar filas con nulos",
        "No imputar",
    ],
    index=0,
)

custom_num_fill = 0.0
if num_impute_strategy == "Valor constante personalizado":
    custom_num_fill = st.sidebar.number_input("Valor numérico para imputar", value=0.0, step=0.5)

cat_impute_strategy = st.sidebar.selectbox(
    "Estrategia de imputación categórica",
    options=[
        "Moda (valor más frecuente)",
        "Etiqueta 'Desconocido'",
        "No imputar",
    ],
    index=0,
)

target_impute_cols = st.sidebar.multiselect(
    "Columnas a imputar (por defecto las que tienen nulos)",
    options=df_work.columns.tolist(),
    default=cols_with_nulls,
)

imputed_summary = []
for col in target_impute_cols:
    null_before = int(df_work[col].isna().sum())
    if null_before == 0:
        continue
    if col in numeric_cols:
        if num_impute_strategy == "Mediana (robusta a outliers)":
            fill_val = df_work[col].median()
            df_work[col] = df_work[col].fillna(fill_val)
            imputed_summary.append(f"`{col}`: {null_before} nulos → mediana ({fill_val:.2f})")
        elif num_impute_strategy == "Media (promedio)":
            fill_val = df_work[col].mean()
            df_work[col] = df_work[col].fillna(fill_val)
            imputed_summary.append(f"`{col}`: {null_before} nulos → media ({fill_val:.2f})")
        elif num_impute_strategy == "Valor constante personalizado":
            df_work[col] = df_work[col].fillna(custom_num_fill)
            imputed_summary.append(f"`{col}`: {null_before} nulos → constante ({custom_num_fill})")
        elif num_impute_strategy == "Interpolación lineal":
            df_work[col] = df_work[col].interpolate(method="linear").bfill().ffill()
            imputed_summary.append(f"`{col}`: {null_before} nulos → interpolación lineal")
        elif num_impute_strategy == "Eliminar filas con nulos":
            df_work = df_work.dropna(subset=[col]).reset_index(drop=True)
            imputed_summary.append(f"`{col}`: {null_before} filas eliminadas")
    else:
        if cat_impute_strategy == "Moda (valor más frecuente)":
            mode_vals = df_work[col].mode()
            fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Desconocido"
            df_work[col] = df_work[col].fillna(fill_val)
            imputed_summary.append(f"`{col}`: {null_before} nulos → moda ('{fill_val}')")
        elif cat_impute_strategy == "Etiqueta 'Desconocido'":
            df_work[col] = df_work[col].fillna("Desconocido")
            imputed_summary.append(f"`{col}`: {null_before} nulos → 'Desconocido'")

# -----------------------------------------------------------------------------
# 5. DETECCIÓN Y AJUSTE DE DATOS ATÍPICOS (OUTLIERS)
# -----------------------------------------------------------------------------
st.sidebar.header("🎯 5. Detección y Ajuste de Atípicos")
default_outlier_cols = [
    c for c in ["asistencia_pct", "horas_biblioteca_virtual", "clics_material_extra", "nota_corte1", "nota_corte2", "nota_final"]
    if c in numeric_cols
]
outlier_cols = st.sidebar.multiselect(
    "Columnas numéricas a evaluar para outliers",
    options=numeric_cols,
    default=default_outlier_cols,
)

outlier_method = st.sidebar.selectbox(
    "Método de detección de atípicos",
    options=[
        "IQR (Rango Intercuartílico)",
        "Z-Score (Desviación Estándar)",
        "Z-Score Modificado (MAD)",
        "Percentiles (Extremos)",
    ],
    index=0,
)

if outlier_method == "IQR (Rango Intercuartílico)":
    outlier_threshold = st.sidebar.slider("Multiplicador IQR (k)", min_value=0.5, max_value=3.5, value=1.5, step=0.1)
elif outlier_method == "Z-Score (Desviación Estándar)":
    outlier_threshold = st.sidebar.slider("Umbral |Z-Score|", min_value=1.5, max_value=4.5, value=2.5, step=0.1)
elif outlier_method == "Z-Score Modificado (MAD)":
    outlier_threshold = st.sidebar.slider("Umbral |Z-Modificado|", min_value=1.5, max_value=4.5, value=3.0, step=0.1)
else:
    outlier_threshold = st.sidebar.slider("Percentil de corte inferior/superior (%)", min_value=1.0, max_value=15.0, value=5.0, step=0.5)

outlier_action = st.sidebar.selectbox(
    "Acción de ajuste sobre valores atípicos",
    options=[
        "Solo detectar (sin modificar valores)",
        "Winsorización / Recorte a límites (Clipping)",
        "Reemplazar por Mediana",
        "Reemplazar por Media",
        "Eliminar registros atípicos",
    ],
    index=1,
)

df_before_outliers = df_work.copy()
outlier_report = []
rows_to_drop_mask = pd.Series(False, index=df_work.index)

for col in outlier_cols:
    mask, low_bound, high_bound = detect_outliers_mask(df_work[col], outlier_method, outlier_threshold)
    n_out = int(mask.sum())
    outlier_report.append(
        {
            "Columna": col,
            "Límite Inferior": round(low_bound, 3) if pd.notna(low_bound) else np.nan,
            "Límite Superior": round(high_bound, 3) if pd.notna(high_bound) else np.nan,
            "Atípicos Detectados": n_out,
            "% del Total": round((n_out / len(df_work)) * 100, 2) if len(df_work) > 0 else 0.0,
        }
    )
    if n_out > 0:
        if outlier_action == "Winsorización / Recorte a límites (Clipping)":
            df_work[col] = df_work[col].clip(lower=low_bound, upper=high_bound)
        elif outlier_action == "Reemplazar por Mediana":
            med_val = df_work.loc[~mask, col].median()
            df_work.loc[mask, col] = med_val
        elif outlier_action == "Reemplazar por Media":
            mean_val = df_work.loc[~mask, col].mean()
            df_work.loc[mask, col] = mean_val
        elif outlier_action == "Eliminar registros atípicos":
            rows_to_drop_mask = rows_to_drop_mask | mask

if outlier_action == "Eliminar registros atípicos" and rows_to_drop_mask.any():
    df_work = df_work.loc[~rows_to_drop_mask].reset_index(drop=True)

if verify_domain_bounds:
    for grade_col in ["nota_corte1", "nota_corte2", "nota_final"]:
        if grade_col in df_work.columns and pd.api.types.is_numeric_dtype(df_work[grade_col]):
            df_work[grade_col] = df_work[grade_col].clip(0.0, 5.0)
    if "asistencia_pct" in df_work.columns and pd.api.types.is_numeric_dtype(df_work["asistencia_pct"]):
        df_work["asistencia_pct"] = df_work["asistencia_pct"].clip(0.0, 100.0)
    for non_neg in ["horas_biblioteca_virtual", "clics_material_extra"]:
        if non_neg in df_work.columns and pd.api.types.is_numeric_dtype(df_work[non_neg]):
            df_work[non_neg] = df_work[non_neg].clip(lower=0.0)

# -----------------------------------------------------------------------------
# 6. AYUDAS DE VISUALIZACIÓN Y FILTROS DEL EDA
# -----------------------------------------------------------------------------
st.sidebar.header("🎨 6. Ayudas de Visualización")
color_palette = st.sidebar.selectbox(
    "Paleta de colores",
    options=["Plotly", "D3", "G10", "Safe", "Vivid", "Set2"],
    index=0,
)
palette_map = {
    "Plotly": px.colors.qualitative.Plotly,
    "D3": px.colors.qualitative.D3,
    "G10": px.colors.qualitative.G10,
    "Safe": px.colors.qualitative.Safe,
    "Vivid": px.colors.qualitative.Vivid,
    "Set2": px.colors.qualitative.Set2,
}
active_colors = palette_map[color_palette]

pass_threshold = st.sidebar.slider(
    "Umbral de aprobación (Nota Final)",
    min_value=1.0,
    max_value=4.5,
    value=3.0,
    step=0.1,
)

show_trendlines = st.sidebar.checkbox("Mostrar líneas de tendencia (OLS) en dispersión", value=True)
show_marginal = st.sidebar.checkbox("Mostrar marginales (box/rug) en histogramas", value=True)
n_bins = st.sidebar.slider("Número de intervalos (bins) en histogramas", min_value=8, max_value=40, value=18)

st.sidebar.header("🔍 7. Filtros de Segmentación")
df_eda = df_work.copy()
for cat_col in categorical_cols:
    unique_vals = sorted(df_eda[cat_col].dropna().unique().tolist())
    if 1 < len(unique_vals) <= 15:
        chosen = st.sidebar.multiselect(f"Filtrar `{cat_col}`", options=unique_vals, default=unique_vals)
        df_eda = df_eda[df_eda[cat_col].isin(chosen)]

if "nota_final" in df_eda.columns and pd.api.types.is_numeric_dtype(df_eda["nota_final"]):
    df_eda["estado_academico"] = np.where(df_eda["nota_final"] >= pass_threshold, "Aprobado", "Reprobado")

# Construir contexto actualizado del EDA para el modelo LLM
eda_context_text = build_eda_context(
    df_raw=df_raw,
    df_eda=df_eda,
    numeric_cols=numeric_cols,
    categorical_cols=categorical_cols,
    logs_preproceso=logs_preproceso,
    imputed_summary=imputed_summary,
    outlier_report=outlier_report,
    pass_threshold=pass_threshold,
)

# -----------------------------------------------------------------------------
# INDICADORES CLAVE (KPIs)
# -----------------------------------------------------------------------------
st.subheader("📊 Resumen Ejecutivo Post-Preprocesamiento")
k1, k2, k3, k4, k5 = st.columns(5)

total_raw = len(df_raw)
total_final = len(df_eda)
nulls_raw = int(df_raw.isna().sum().sum())
nulls_clean = int(df_work.isna().sum().sum())
total_outliers_found = sum(r["Atípicos Detectados"] for r in outlier_report)

k1.metric("Registros Activos", f"{total_final}", f"De {total_raw} originales")
k2.metric("Nulos Restantes", f"{nulls_clean}", f"-{nulls_raw - nulls_clean} imputados" if nulls_raw >= nulls_clean else f"+{nulls_clean - nulls_raw}")
k3.metric("Atípicos Evaluados", f"{total_outliers_found}", outlier_action.split("(")[0].strip())

if "nota_final" in df_eda.columns and len(df_eda) > 0:
    avg_grade = df_eda["nota_final"].mean()
    pass_rate = (df_eda["nota_final"] >= pass_threshold).mean() * 100
    k4.metric("Promedio Nota Final", f"{avg_grade:.2f} / 5.00")
    k5.metric(f"Aprobación (≥ {pass_threshold:.1f})", f"{pass_rate:.1f}%")
else:
    k4.metric("Columnas Activas", f"{df_eda.shape[1]}")
    k5.metric("Variables Numéricas", f"{len(numeric_cols)}")

st.divider()

# -----------------------------------------------------------------------------
# PESTAÑAS PRINCIPALES DEL WORKFLOW (INCLUYE HALLAZGOS LLM Y CHAT EDA)
# -----------------------------------------------------------------------------
tab_prep, tab_outliers, tab_eda_dist, tab_eda_trends, tab_cat, tab_llm = st.tabs(
    [
        "🧹 1. Limpieza e Imputación",
        "🎯 2. Ajuste de Atípicos",
        "📈 3. EDA: Distribuciones",
        "🔗 4. Tendencias y Correlaciones",
        "🏫 5. Análisis Categórico y Texto",
        "🤖 6. Hallazgos IA y Chat EDA (Groq)",
    ]
)

# === TAB 1: LIMPIEZA E IMPUTACIÓN ===
with tab_prep:
    st.subheader("Auditoría de Calidad: Antes vs. Después del Preprocesamiento")
    c_audit1, c_audit2 = st.columns(2)

    with c_audit1:
        st.markdown("**Diagnóstico Inicial (Dataset Crudo)**")
        diag_raw = pd.DataFrame(
            {
                "Columna": df_raw.columns,
                "Tipo Original": df_raw.dtypes.astype(str).values,
                "Nulos Originales": df_raw.isna().sum().values,
                "Únicos": df_raw.nunique(dropna=True).values,
            }
        )
        st.dataframe(diag_raw, use_container_width=True, hide_index=True)

    with c_audit2:
        st.markdown("**Estado Actual (Dataset Limpio e Imputado)**")
        diag_clean = pd.DataFrame(
            {
                "Columna": df_work.columns,
                "Tipo Actual": df_work.dtypes.astype(str).values,
                "Nulos Actuales": df_work.isna().sum().values,
                "Únicos": df_work.nunique(dropna=True).values,
            }
        )
        st.dataframe(diag_clean, use_container_width=True, hide_index=True)

    st.markdown("**Bitácora de Transformaciones Ejecutadas:**")
    all_logs = logs_preproceso + imputed_summary
    if all_logs:
        for item in all_logs:
            st.write(f"- {item}")
    else:
        st.write("- Sin transformaciones pendientes o requeridas.")

    st.subheader("Vista Previa del Dataset Procesado")
    st.dataframe(df_work, use_container_width=True)

    d_col1, d_col2 = st.columns(2)
    with d_col1:
        csv_bytes = df_work.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Descargar Dataset Limpio (.CSV)",
            data=csv_bytes,
            file_name="datos_limpios_procesados.csv",
            mime="text/csv",
        )
    with d_col2:
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            df_work.to_excel(writer, index=False, sheet_name="Datos_Limpios")
            pd.DataFrame(outlier_report).to_excel(writer, index=False, sheet_name="Reporte_Outliers")
        st.download_button(
            label="📥 Descargar Dataset Limpio (.XLSX)",
            data=excel_buffer.getvalue(),
            file_name="datos_limpios_procesados.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

# === TAB 2: DETECCIÓN Y AJUSTE DE ATÍPICOS ===
with tab_outliers:
    st.subheader(f"Reporte de Valores Atípicos — Método: {outlier_method}")
    rep_df = pd.DataFrame(outlier_report)
    st.dataframe(rep_df, use_container_width=True, hide_index=True)

    if outlier_cols:
        inspect_col = st.selectbox(
            "Selecciona una variable numérica para comparar Antes vs. Después del ajuste de atípicos:",
            options=outlier_cols,
        )
        comp_df = pd.DataFrame(
            {
                "Antes del Ajuste": df_before_outliers[inspect_col],
                "Después del Ajuste": df_work[inspect_col].reindex(df_before_outliers.index),
            }
        ).melt(var_name="Etapa", value_name=inspect_col).dropna()

        fig_out_comp = px.box(
            comp_df,
            x="Etapa",
            y=inspect_col,
            color="Etapa",
            points="all",
            title=f"Comparación de Dispersión y Atípicos en '{inspect_col}'",
            color_discrete_sequence=active_colors,
        )
        st.plotly_chart(fig_out_comp, use_container_width=True)

        mask_inspect, low_b, high_b = detect_outliers_mask(df_before_outliers[inspect_col], outlier_method, outlier_threshold)
        if mask_inspect.any():
            st.markdown(f"**Registros detectados como atípicos en `{inspect_col}` (Rango normal: [{low_b:.2f}, {high_b:.2f}]):**")
            st.dataframe(df_before_outliers.loc[mask_inspect], use_container_width=True)
        else:
            st.success(f"No se detectaron valores atípicos en `{inspect_col}` bajo el umbral actual ({outlier_threshold}).")
    else:
        st.info("Selecciona al menos una columna numérica en la sección '5. Detección y Ajuste de Atípicos' de la barra lateral.")

# === TAB 3: EDA - DISTRIBUCIONES Y ESTADÍSTICOS ===
with tab_eda_dist:
    st.subheader("Estadísticas Descriptivas (Dataset Filtrado y Procesado)")
    if numeric_cols:
        desc_stats = df_eda[numeric_cols].describe().T
        desc_stats["mediana"] = df_eda[numeric_cols].median()
        desc_stats["asimetria_skew"] = df_eda[numeric_cols].skew()
        desc_stats["curtosis"] = df_eda[numeric_cols].kurt()
        st.dataframe(desc_stats.round(3), use_container_width=True)

        c_dist1, c_dist2 = st.columns(2)
        with c_dist1:
            dist_var = st.selectbox("Variable numérica para histograma:", options=numeric_cols, index=len(numeric_cols) - 1)
            color_by_cat = st.selectbox(
                "Segmentar histograma por categoría (opcional):",
                options=["Ninguno"] + [c for c in df_eda.columns if c in categorical_cols or c == "estado_academico"],
                index=0,
            )
            fig_hist = px.histogram(
                df_eda,
                x=dist_var,
                color=None if color_by_cat == "Ninguno" else color_by_cat,
                nbins=n_bins,
                marginal="box" if show_marginal else None,
                barmode="overlay",
                opacity=0.78,
                title=f"Distribución de {dist_var}",
                color_discrete_sequence=active_colors,
            )
            if dist_var in {"nota_corte1", "nota_corte2", "nota_final"}:
                fig_hist.add_vline(
                    x=pass_threshold,
                    line_dash="dash",
                    line_color="crimson",
                    annotation_text=f"Umbral ({pass_threshold:.1f})",
                )
            st.plotly_chart(fig_hist, use_container_width=True)

        with c_dist2:
            grade_candidates = [c for c in ["nota_corte1", "nota_corte2", "nota_final"] if c in numeric_cols]
            default_multi = grade_candidates if len(grade_candidates) >= 2 else numeric_cols[:3]
            multi_box_cols = st.multiselect(
                "Variables a comparar en Boxplot / Violín:",
                options=numeric_cols,
                default=default_multi,
            )
            chart_shape = st.radio("Tipo de gráfico comparativo:", ["Boxplot", "Violín"], horizontal=True)
            if multi_box_cols:
                melted_box = df_eda[multi_box_cols].melt(var_name="Variable", value_name="Valor")
                if chart_shape == "Boxplot":
                    fig_multi = px.box(
                        melted_box,
                        x="Variable",
                        y="Valor",
                        color="Variable",
                        title="Comparación de Distribuciones Numéricas",
                        color_discrete_sequence=active_colors,
                    )
                else:
                    fig_multi = px.violin(
                        melted_box,
                        x="Variable",
                        y="Valor",
                        color="Variable",
                        box=True,
                        title="Densidad y Cuartiles por Variable",
                        color_discrete_sequence=active_colors,
                    )
                st.plotly_chart(fig_multi, use_container_width=True)
    else:
        st.warning("No hay columnas numéricas seleccionadas para graficar distribuciones.")

# === TAB 4: TENDENCIAS Y CORRELACIONES ===
with tab_eda_trends:
    st.subheader("Análisis de Relaciones, Tendencias y Correlaciones")
    if len(numeric_cols) >= 2:
        c_tr1, c_tr2, c_tr3 = st.columns(3)
        with c_tr1:
            x_var = st.selectbox("Eje X (Variable independiente):", options=numeric_cols, index=0)
        with c_tr2:
            y_default = numeric_cols.index("nota_final") if "nota_final" in numeric_cols else min(1, len(numeric_cols) - 1)
            y_var = st.selectbox("Eje Y (Variable dependiente):", options=numeric_cols, index=y_default)
        with c_tr3:
            color_scatter = st.selectbox(
                "Color / Agrupación:",
                options=["Ninguno"] + [c for c in df_eda.columns if c in categorical_cols or c == "estado_academico"],
                index=0,
            )

        size_opts = ["Ninguno"] + [c for c in numeric_cols if c not in {x_var, y_var}]
        size_scatter = st.selectbox("Tamaño de burbuja (opcional):", options=size_opts, index=0)

        fig_scatter = px.scatter(
            df_eda,
            x=x_var,
            y=y_var,
            color=None if color_scatter == "Ninguno" else color_scatter,
            size=None if size_scatter == "Ninguno" else size_scatter,
            trendline="ols" if show_trendlines else None,
            hover_data=[c for c in ["id_estudiante", "facultad", "horario_estudio"] if c in df_eda.columns],
            title=f"Relación y Tendencia: {x_var} vs. {y_var}",
            color_discrete_sequence=active_colors,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        cortes_disponibles = [c for c in ["nota_corte1", "nota_corte2", "nota_final"] if c in numeric_cols]
        if len(cortes_disponibles) >= 2:
            st.subheader("Tendencia Académica a lo Largo de los Cortes")
            group_trend_opts = ["General"] + [c for c in categorical_cols if c in df_eda.columns]
            group_trend = st.selectbox("Agrupar evolución de cortes por:", options=group_trend_opts, index=0)

            if group_trend == "General":
                means_corte = df_eda[cortes_disponibles].mean().reset_index()
                means_corte.columns = ["Evaluación", "Promedio"]
                fig_line = px.line(
                    means_corte,
                    x="Evaluación",
                    y="Promedio",
                    markers=True,
                    title="Evolución del Promedio General por Corte",
                    color_discrete_sequence=active_colors,
                )
            else:
                means_corte = df_eda.groupby(group_trend, as_index=False)[cortes_disponibles].mean()
                means_melted = means_corte.melt(id_vars=[group_trend], var_name="Evaluación", value_name="Promedio")
                fig_line = px.line(
                    means_melted,
                    x="Evaluación",
                    y="Promedio",
                    color=group_trend,
                    markers=True,
                    title=f"Evolución del Promedio por Corte según '{group_trend}'",
                    color_discrete_sequence=active_colors,
                )
            fig_line.update_yaxes(range=[0, 5.2])
            st.plotly_chart(fig_line, use_container_width=True)

        st.subheader("Matriz de Correlación")
        corr_type = st.radio("Coeficiente de correlación:", ["pearson", "spearman"], horizontal=True)
        corr_mat = df_eda[numeric_cols].corr(method=corr_type).round(2)
        fig_heatmap = px.imshow(
            corr_mat,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title=f"Mapa de Calor de Correlación ({corr_type.capitalize()})",
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)
    else:
        st.info("Selecciona al menos dos variables numéricas para visualizar relaciones y correlaciones.")

# === TAB 5: ANÁLISIS CATEGÓRICO Y COMENTARIOS ===
with tab_cat:
    st.subheader("Desempeño por Variables Categóricas")
    avail_cats = [c for c in categorical_cols if c in df_eda.columns]

    if avail_cats and numeric_cols:
        c_cat1, c_cat2 = st.columns(2)
        with c_cat1:
            cat_x = st.selectbox("Variable categórica (Eje X):", options=avail_cats, index=0)
        with c_cat2:
            num_y_default = numeric_cols.index("nota_final") if "nota_final" in numeric_cols else 0
            num_y = st.selectbox("Métrica numérica a resumir (Eje Y):", options=numeric_cols, index=num_y_default)

        agg_func = st.radio("Estadístico de agregación:", ["Promedio", "Mediana", "Conteo"], horizontal=True)

        if agg_func == "Promedio":
            grouped = df_eda.groupby(cat_x, as_index=False)[num_y].mean().round(2)
        elif agg_func == "Mediana":
            grouped = df_eda.groupby(cat_x, as_index=False)[num_y].median().round(2)
        else:
            grouped = df_eda.groupby(cat_x, as_index=False)[num_y].count()

        g1, g2 = st.columns(2)
        with g1:
            fig_bar = px.bar(
                grouped,
                x=cat_x,
                y=num_y,
                color=cat_x,
                text_auto=True,
                title=f"{agg_func} de '{num_y}' por '{cat_x}'",
                color_discrete_sequence=active_colors,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with g2:
            if "estado_academico" in df_eda.columns:
                cross_df = df_eda.groupby([cat_x, "estado_academico"], as_index=False).size()
                fig_stack = px.bar(
                    cross_df,
                    x=cat_x,
                    y="size",
                    color="estado_academico",
                    barmode="group",
                    text_auto=True,
                    labels={"size": "Estudiantes", "estado_academico": "Estado"},
                    title=f"Aprobados vs. Reprobados por '{cat_x}' (Umbral: {pass_threshold:.1f})",
                    color_discrete_map={"Aprobado": "#2E86AB", "Reprobado": "#D9534F"},
                )
                st.plotly_chart(fig_stack, use_container_width=True)

    if "comentario_retro" in df_eda.columns:
        st.subheader("Explorador de Retroalimentación Estudiantil (`comentario_retro`)")
        search_kw = st.text_input("Buscar palabra clave en comentarios (ej. 'internet', 'grupo', 'trabajo', 'profesor'):", value="")
        comments_df = df_eda[[c for c in ["id_estudiante", "facultad", "nota_final", "comentario_retro"] if c in df_eda.columns]].copy()
        if search_kw.strip():
            comments_df = comments_df[
                comments_df["comentario_retro"].str.contains(search_kw.strip(), case=False, na=False)
            ]
        st.caption(f"Mostrando {len(comments_df)} comentarios.")
        st.dataframe(comments_df, use_container_width=True, hide_index=True)

# === TAB 6: HALLAZGOS CON LLM (GROQ + GOOGLE GEMMA) Y CHAT INTERACTIVO ===
with tab_llm:
    st.subheader(f"🤖 Reporte de Hallazgos Automáticos y Chat sobre el EDA (`{active_llm_model}`)")

    if "llm_findings_report" not in st.session_state:
        st.session_state["llm_findings_report"] = ""
    if "eda_chat_history" not in st.session_state:
        st.session_state["eda_chat_history"] = []

    with st.expander("📋 Ver resumen estadístico que recibe el LLM como contexto", expanded=False):
        st.code(eda_context_text, language="text")

    if not groq_api_key.strip():
        st.warning(
            "🔑 Ingresa tu **Groq API Key** en la sección `0. Configuración LLM (Groq API)` de la barra lateral "
            "para habilitar la generación de hallazgos y el chat interactivo sobre tu EDA."
        )
    else:
        col_gen1, col_gen2 = st.columns([2, 1])
        with col_gen1:
            report_focus = st.selectbox(
                "Enfoque del reporte de hallazgos:",
                options=[
                    "Informe Ejecutivo Completo (Calidad de datos, correlaciones, rendimiento y recomendaciones)",
                    "Diagnóstico de Riesgo Académico y Deserción",
                    "Impacto de Hábitos de Estudio, Asistencia y Tutorías",
                    "Auditoría Técnica de Preprocesamiento y Outliers",
                ],
                index=0,
            )
        with col_gen2:
            st.write("")
            st.write("")
            generate_btn = st.button("✨ Generar Hallazgos con LLM", type="primary", use_container_width=True)

        if generate_btn:
            with st.spinner(f"Analizando resultados del EDA con {active_llm_model} en Groq..."):
                try:
                    client = Groq(api_key=groq_api_key.strip())
                    system_prompt = (
                        "Eres un científico de datos senior y analista educativo experto. "
                        "Tu tarea es redactar hallazgos claros, rigurosos y accionables basados EXCLUSIVAMENTE "
                        "en los datos estadísticos, correlaciones, limpieza y métricas del EDA proporcionados. "
                        "Usa formato Markdown estructurado con encabezados, viñetas y cifras exactas del contexto. "
                        "Responde siempre en español."
                    )
                    user_prompt = (
                        f"Genera un reporte detallado bajo el enfoque: '{report_focus}'.

"
                        f"Incluye:
"
                        f"1. Resumen ejecutivo de la calidad de los datos y efecto del preprocesamiento/outliers.
"
                        f"2. Principales hallazgos cuantitativos (distribuciones, correlaciones fuertes/débiles y tasas de aprobación).
"
                        f"3. Comparativa entre segmentos categóricos y patrones en los comentarios estudiantiles.
"
                        f"4. Recomendaciones pedagógicas y de gestión basadas en la evidencia.

"
                        f"{eda_context_text}"
                    )
                    response = client.chat.completions.create(
                        model=active_llm_model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=llm_temperature,
                        max_tokens=2048,
                    )
                    st.session_state["llm_findings_report"] = response.choices[0].message.content
                except Exception as e:
                    st.error(f"Error al consultar Groq API: {e}")

        # Mostrar y permitir editar/exportar los hallazgos generados
        if st.session_state["llm_findings_report"]:
            st.markdown("### 📝 Hallazgos Generados por el Modelo")
            edited_report = st.text_area(
                "Puedes revisar o editar el texto de los hallazgos antes de exportarlo:",
                value=st.session_state["llm_findings_report"],
                height=340,
            )
            st.session_state["llm_findings_report"] = edited_report

            with st.expander("👁️ Vista previa renderizada en Markdown", expanded=True):
                st.markdown(edited_report)

            # Botones de exportación en Markdown, TXT y JSON (incluyendo historial de chat)
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M")
            full_export_md = (
                f"# Reporte de Hallazgos del EDA — Modelo: {active_llm_model}
"
                f"Fecha de generación: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

"
                f"{edited_report}

"
                f"---
## Contexto Estadístico Utilizado
```text
{eda_context_text}
```
"
            )
            if st.session_state["eda_chat_history"]:
                full_export_md += "
---
## Historial de Preguntas y Respuestas sobre el EDA
"
                for msg in st.session_state["eda_chat_history"]:
                    rol = "Usuario" if msg["role"] == "user" else f"Asistente ({active_llm_model})"
                    full_export_md += f"
**{rol}:**
{msg['content']}
"

            exp_c1, exp_c2, exp_c3 = st.columns(3)
            with exp_c1:
                st.download_button(
                    label="📥 Exportar Hallazgos (.MD)",
                    data=full_export_md.encode("utf-8"),
                    file_name=f"hallazgos_eda_{timestamp_str}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with exp_c2:
                st.download_button(
                    label="📥 Exportar Hallazgos (.TXT)",
                    data=full_export_md.encode("utf-8"),
                    file_name=f"hallazgos_eda_{timestamp_str}.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with exp_c3:
                export_payload = {
                    "fecha": datetime.now().isoformat(),
                    "modelo_groq": active_llm_model,
                    "enfoque": report_focus,
                    "hallazgos": edited_report,
                    "chat_historial": st.session_state["eda_chat_history"],
                    "contexto_eda": eda_context_text,
                }
                st.download_button(
                    label="📥 Exportar Sesión Completa (.JSON)",
                    data=json.dumps(export_payload, ensure_ascii=False, indent=2).encode("utf-8"),
                    file_name=f"sesion_eda_llm_{timestamp_str}.json",
                    mime="application/json",
                    use_container_width=True,
                )

        st.divider()

        # --- SECCIÓN DE CHAT INTERACTIVO SOBRE EL EDA ---
        st.markdown("### 💬 Chat Interactivo sobre el EDA")
        chat_ctrl1, chat_ctrl2 = st.columns([4, 1])
        with chat_ctrl1:
            st.caption(
                "Haz preguntas específicas sobre correlaciones, facultades, impacto de tutorías, outliers o filtros activos."
            )
        with chat_ctrl2:
            if st.button("🗑️ Limpiar Chat", use_container_width=True):
                st.session_state["eda_chat_history"] = []
                st.rerun()

        for msg in st.session_state["eda_chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_question = st.chat_input("Escribe tu pregunta sobre los datos o el EDA (ej. ¿Qué variable correlaciona más con nota_final?)")
        if user_question:
            st.session_state["eda_chat_history"].append({"role": "user", "content": user_question})
            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):
                with st.spinner("Consultando modelo..."):
                    try:
                        client = Groq(api_key=groq_api_key.strip())
                        messages_payload = [
                            {
                                "role": "system",
                                "content": (
                                    "Eres un asistente experto en ciencia de datos integrado en un dashboard de Streamlit. "
                                    "Responde preguntas del usuario sobre el Análisis Exploratorio de Datos (EDA) "
                                    "apoyándote estrictamente en el siguiente contexto estadístico actualizado. "
                                    "Si te piden un dato que no aparece en el resumen, indícalo con claridad. "
                                    "Responde en español de forma precisa y concisa.

"
                                    f"{eda_context_text}"
                                ),
                            }
                        ]
                        # Incluir historial reciente (últimos 10 mensajes)
                        for m in st.session_state["eda_chat_history"][-10:]:
                            messages_payload.append({"role": m["role"], "content": m["content"]})

                        chat_resp = client.chat.completions.create(
                            model=active_llm_model,
                            messages=messages_payload,
                            temperature=llm_temperature,
                            max_tokens=1536,
                        )
                        assistant_reply = chat_resp.choices[0].message.content
                        st.markdown(assistant_reply)
                        st.session_state["eda_chat_history"].append({"role": "assistant", "content": assistant_reply})
                    except Exception as e:
                        st.error(f"Error en el chat con Groq API: {e}")
