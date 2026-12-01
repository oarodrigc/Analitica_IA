import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# Configuración de la página
st.set_page_config(
    page_title="EDA - Desempeño en Matemáticas Básicas",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Dashboard de Análisis Exploratorio (EDA): Matemáticas Básicas")
st.markdown(
    "Generación de datos sintéticos y análisis exploratorio del desempeño académico "
    "de estudiantes universitarios en un curso de **Matemáticas Básicas**."
)

# --- BARRA LATERAL: PARÁMETROS DE GENERACIÓN ---
st.sidebar.header("⚙️ Configuración de Datos")
n_samples = st.sidebar.slider("Número de estudiantes (muestras)", min_value=120, max_value=1000, value=150, step=10)
seed = st.sidebar.number_input("Semilla aleatoria (reproducibilidad)", min_value=1, max_value=9999, value=42)

if st.sidebar.button("🔄 Regenerar con nueva semilla aleatoria"):
    seed = np.random.randint(1, 9999)
    st.sidebar.info(f"Nueva semilla aplicada: {seed}")

@st.cache_data
def generate_data(n: int, random_seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    
    ids = [f"EST-{1000 + i}" for i in range(n)]
    generos = rng.choice(["Femenino", "Masculino", "No binario"], size=n, p=[0.48, 0.49, 0.03])
    grupos = rng.choice(["Grupo A", "Grupo B", "Grupo C", "Grupo D"], size=n)
    modalidad = rng.choice(["Presencial", "Híbrida"], size=n, p=[0.75, 0.25])
    
    # Variables explicativas con relaciones realistas
    horas_estudio = np.round(rng.gamma(shape=2.5, scale=2.2, size=n).clip(0.5, 20.0), 1)
    asistencia = np.round(rng.beta(a=6.0, b=1.5, size=n) * 100, 1)
    tutorias = rng.poisson(lam=2.0, size=n).clip(0, 10)
    
    # Evaluaciones (escala 0.0 a 5.0, estándar universitario en Colombia)
    base_habilidad = rng.normal(loc=2.5, scale=0.6, size=n)
    efecto_estudio = 0.06 * horas_estudio + 0.012 * (asistencia - 70) + 0.05 * tutorias
    
    parcial_1 = np.round((base_habilidad + efecto_estudio + rng.normal(0, 0.45, size=n)).clip(0.0, 5.0), 2)
    parcial_2 = np.round((base_habilidad + efecto_estudio + rng.normal(0.1, 0.45, size=n)).clip(0.0, 5.0), 2)
    talleres_quizzes = np.round((base_habilidad + efecto_estudio + rng.normal(0.35, 0.35, size=n)).clip(0.0, 5.0), 2)
    
    # Nota final ponderada (30% P1, 35% P2, 35% Talleres/Quizzes)
    nota_final = np.round(0.30 * parcial_1 + 0.35 * parcial_2 + 0.35 * talleres_quizzes, 2)
    estado = np.where(nota_final >= 3.0, "Aprobado", "Reprobado")
    
    # Exactamente 10 columnas
    df = pd.DataFrame({
        "ID_Estudiante": ids,
        "Genero": generos,
        "Grupo": grupos,
        "Horas_Estudio_Semanal": horas_estudio,
        "Asistencia_Porcentaje": asistencia,
        "Tutorias_Asistidas": tutorias,
        "Parcial_1": parcial_1,
        "Parcial_2": parcial_2,
        "Talleres_Quizzes": talleres_quizzes,
        "Nota_Final": nota_final
    })
    return df

df = generate_data(n_samples, seed)

# --- FILTROS EN BARRA LATERAL ---
st.sidebar.header("🔍 Filtros del EDA")
grupos_sel = st.sidebar.multiselect("Filtrar por Grupo", options=sorted(df["Grupo"].unique()), default=sorted(df["Grupo"].unique()))
generos_sel = st.sidebar.multiselect("Filtrar por Género", options=sorted(df["Genero"].unique()), default=sorted(df["Genero"].unique()))

df_filtered = df[(df["Grupo"].isin(grupos_sel)) & (df["Genero"].isin(generos_sel))].copy()
df_filtered["Estado"] = np.where(df_filtered["Nota_Final"] >= 3.0, "Aprobado", "Reprobado")

# --- MÉTRICAS PRINCIPALES (KPIs) ---
st.subheader("1. Resumen Ejecutivo del Curso")
col1, col2, col3, col4 = st.columns(4)

tasa_aprobacion = (df_filtered["Nota_Final"] >= 3.0).mean() * 100 if len(df_filtered) > 0 else 0.0
promedio_final = df_filtered["Nota_Final"].mean() if len(df_filtered) > 0 else 0.0
mediana_final = df_filtered["Nota_Final"].median() if len(df_filtered) > 0 else 0.0
promedio_asistencia = df_filtered["Asistencia_Porcentaje"].mean() if len(df_filtered) > 0 else 0.0

col1.metric("Total Estudiantes", f"{len(df_filtered)}")
col2.metric("Nota Final Promedio", f"{promedio_final:.2f} / 5.00", f"Mediana: {mediana_final:.2f}")
col3.metric("Tasa de Aprobación (≥ 3.0)", f"{tasa_aprobacion:.1f}%")
col4.metric("Asistencia Promedio", f"{promedio_asistencia:.1f}%")

st.divider()

# --- PESTAÑAS DE ANÁLISIS EXPLORATORIO ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Datos y Estadísticas",
    "📈 Distribuciones",
    "🔗 Correlaciones y Dispersión",
    "🏫 Comparativa por Grupos"
])

with tab1:
    st.subheader("Vista Previa del Dataset (10 Columnas)")
    st.caption(f"Dimensiones actuales del dataset base: {df.shape[0]} filas × {df.shape[1]} columnas.")
    st.dataframe(df_filtered.drop(columns=["Estado"]), use_container_width=True)
    
    csv = df_filtered.drop(columns=["Estado"]).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Descargar dataset en CSV",
        data=csv,
        file_name="desempeno_matematicas_basicas.csv",
        mime="text/csv"
    )
    
    st.subheader("Estadísticas Descriptivas (Variables Numéricas)")
    st.dataframe(df_filtered.describe().T.round(2), use_container_width=True)
    
    st.subheader("Calidad de Datos (Tipos y Valores Nulos)")
    info_df = pd.DataFrame({
        "Columna": df.columns,
        "Tipo de Dato": df.dtypes.astype(str).values,
        "Valores Nulos": df.isnull().sum().values,
        "Valores Únicos": df.nunique().values
    })
    st.dataframe(info_df, use_container_width=True)

with tab2:
    st.subheader("Distribución de Calificaciones y Hábitos")
    c1, c2 = st.columns(2)
    
    with c1:
        fig_hist = px.histogram(
            df_filtered,
            x="Nota_Final",
            color="Estado",
            nbins=20,
            marginal="box",
            title="Distribución de la Nota Final (Umbral de aprobación: 3.0)",
            color_discrete_map={"Aprobado": "#2E86AB", "Reprobado": "#D9534F"}
        )
        fig_hist.add_vline(x=3.0, line_dash="dash", line_color="black", annotation_text="Nota mínima (3.0)")
        st.plotly_chart(fig_hist, use_container_width=True)
        
    with c2:
        notas_melt = df_filtered.melt(
            id_vars=["ID_Estudiante"],
            value_vars=["Parcial_1", "Parcial_2", "Talleres_Quizzes", "Nota_Final"],
            var_name="Evaluación",
            value_name="Calificación"
        )
        fig_box = px.box(
            notas_melt,
            x="Evaluación",
            y="Calificación",
            color="Evaluación",
            title="Comparación de Dispersión por Componente Evaluativo"
        )
        st.plotly_chart(fig_box, use_container_width=True)

with tab3:
    st.subheader("Análisis de Correlación y Factores Asociados")
    num_cols = df_filtered.select_dtypes(include=[np.number]).columns
    corr_matrix = df_filtered[num_cols].corr().round(2)
    
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Matriz de Correlación de Pearson"
    )
    st.plotly_chart(fig_corr, use_container_width=True)
    
    c3, c4 = st.columns(2)
    with c3:
        fig_scatter1 = px.scatter(
            df_filtered,
            x="Horas_Estudio_Semanal",
            y="Nota_Final",
            color="Estado",
            trendline="ols",
            title="Horas de Estudio Semanal vs. Nota Final",
            color_discrete_map={"Aprobado": "#2E86AB", "Reprobado": "#D9534F"}
        )
        st.plotly_chart(fig_scatter1, use_container_width=True)
        
    with c4:
        fig_scatter2 = px.scatter(
            df_filtered,
            x="Asistencia_Porcentaje",
            y="Nota_Final",
            size="Tutorias_Asistidas",
            color="Grupo",
            title="Asistencia (%) y Tutorías vs. Nota Final"
        )
        st.plotly_chart(fig_scatter2, use_container_width=True)

with tab4:
    st.subheader("Desempeño Comparativo por Grupo y Género")
    c5, c6 = st.columns(2)
    
    with c5:
        fig_violin = px.violin(
            df_filtered,
            x="Grupo",
            y="Nota_Final",
            color="Grupo",
            box=True,
            points="all",
            title="Distribución de Nota Final por Grupo"
        )
        st.plotly_chart(fig_violin, use_container_width=True)
        
    with c6:
        resumen_grupo = df_filtered.groupby(["Grupo", "Estado"], as_index=False).size()
        fig_bar = px.bar(
            resumen_grupo,
            x="Grupo",
            y="size",
            color="Estado",
            barmode="group",
            title="Cantidad de Aprobados y Reprobados por Grupo",
            labels={"size": "Número de Estudiantes"},
            color_discrete_map={"Aprobado": "#2E86AB", "Reprobado": "#D9534F"}
        )
        st.plotly_chart(fig_bar, use_container_width=True)
