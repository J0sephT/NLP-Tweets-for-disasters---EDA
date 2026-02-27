import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# 1. Configuración básica
st.set_page_config(page_title="Disaster Tweets EDA", layout="wide")
st.title("Exploratory Data Analysis: Disaster Tweets")
st.markdown("Dashboard interactivo mostrando los hallazgos principales de nuestro NLP EDA.")

# Carga de datos (Usamos caché para que no se recargue cada vez)
@st.cache_data
def load_data():
    return pd.read_csv("train_clean_ready.csv")

df = load_data()

# Sidebar para navegación
st.sidebar.header("Navegación")
opcion = st.sidebar.radio("Ir a:", ["Vista General", "Análisis de Longitud", "Nubes de Palabras", "Modelo Base (Resultados)"])

# VISTA GENERAL 
if opcion == "Vista General":
    st.header("1. Dataset Overview")
    st.write("Vista previa de los datos limpios y procesados:")
    st.dataframe(df.head())
    
    st.subheader("Distribución de Clases (Target)")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x='target', data=df, palette='viridis', ax=ax)
    ax.set_xticklabels(['No Desastre (0)', 'Desastre (1)'])
    st.pyplot(fig)

# LONGITUD
elif opcion == "Análisis de Longitud":
    st.header("2. Impacto de la longitud del texto")
    st.write("¿Tienen los tweets de emergencias reales más palabras?")
    
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(data=df, x='word_count', hue='target', kde=True, bins=30, palette='viridis', ax=ax)
    st.pyplot(fig)

# SE WORD CLOUDs
elif opcion == "Nubes de Palabras":
    st.header("3. Análisis Léxico")
    
    # Separar textos
    texto_desastre = " ".join(df[df['target'] == 1]['text_clean'].dropna())
    texto_normal = " ".join(df[df['target'] == 0]['text_clean'].dropna())
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Desastres (1)")
        wc_des = WordCloud(width=400, height=400, background_color='black', colormap='Reds').generate(texto_desastre)
        fig, ax = plt.subplots()
        ax.imshow(wc_des, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)
        
    with col2:
        st.subheader("No Desastres (0)")
        wc_norm = WordCloud(width=400, height=400, background_color='black', colormap='Blues').generate(texto_normal)
        fig, ax = plt.subplots()
        ax.imshow(wc_norm, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)

elif opcion == "Modelo Base (Resultados)":
    st.header("4. Baseline Model Performance")
    st.markdown("""
    **Modelo:** Regresión Logística + TF-IDF
    * **Accuracy General:** 79.83%
    * **Precision (Clase 1):** 0.83
    * **Recall (Clase 1):** 0.66
    
    *El modelo es muy confiable cuando detecta un desastre (alta precisión), pero aún se le escapan algunos eventos reales (recall moderado).*
    """)