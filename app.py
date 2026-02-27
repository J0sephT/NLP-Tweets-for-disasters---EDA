import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# 1. Configuración de página
st.set_page_config(page_title="Disaster Tweets EDA", layout="wide")

# Estilos CSS personalizados
st.markdown("""
    <style>
    .main {background-color: #f8f9fa;}
    h1, h2, h3 {color: #2c3e50;}
    .stAlert {border-radius: 10px;}
    </style>
""", unsafe_allow_html=True)

st.title("Análisis Exploratorio: NLP en Tweets de Desastres")
st.markdown("---")

# 2. Carga de datos
@st.cache_data
def load_data():
    return pd.read_csv("train_clean_ready.csv")

df = load_data()

# 3. Sidebar rediseñado
with st.sidebar:
    st.header("Navegación")
    opcion = st.radio("Selecciona una sección:", 
                      ["Vista General", 
                       "Análisis de Longitud", 
                       "Nubes de Palabras", 
                       "Resultados del Modelo"])
    st.markdown("---")
    st.markdown("**Proyecto de NLP**\n\nExploración de datos para clasificación de emergencias.")

# --- SECCIÓN 1: VISTA GENERAL ---
if opcion == "Vista General":
    st.header("1. Vista General del Dataset")
    st.write("Antes de modelar, es vital entender la forma y distribución de nuestros datos limpios.")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total de Tweets (Limpios)", f"{len(df):,}")
    col2.metric("Desastres Reales (1)", f"{len(df[df.target==1]):,}")
    col3.metric("No Desastres (0)", f"{len(df[df.target==0]):,}")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_izq, col_der = st.columns([2, 1])
    with col_izq:
        st.subheader("Distribución de Clases")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.countplot(x='target', data=df, palette=['#3498db', '#e74c3c'], ax=ax)
        ax.set_xticklabels(['No Desastre (0)', 'Desastre (1)'])
        ax.set_ylabel("Cantidad de Tweets")
        st.pyplot(fig)
        
    with col_der:
        st.info("Insight Analítico:\n\nEl dataset está relativamente balanceado, aunque tenemos más ejemplos de 'No Desastres'. Esto es una buena noticia porque no necesitaremos aplicar técnicas complejas de sobremuestreo (como SMOTE) para entrenar nuestro modelo base.")
        
    with st.expander("Ver muestra de los datos procesados"):
        st.dataframe(df.head(10), use_container_width=True)

# --- SECCIÓN 2: LONGITUD ---
elif opcion == "Análisis de Longitud":
    st.header("2. ¿La longitud importa en una emergencia?")
    
    col_izq, col_der = st.columns([2, 1])
    
    with col_izq:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(data=df, x='word_count', hue='target', kde=True, bins=30, 
                     palette={0: '#3498db', 1: '#e74c3c'}, ax=ax)
        ax.set_title("Distribución de Palabras por Tweet")
        ax.set_xlabel("Cantidad de Palabras")
        ax.set_ylabel("Frecuencia")
        st.pyplot(fig)
        
    with col_der:
        st.success("Insight Analítico:\n\nObservamos una diferencia sutil pero importante. Los tweets de emergencias reales (rojo) tienden a ser más largos y descriptivos (pico entre 15-20 palabras). Los tweets normales (azul) son más variables y suelen ser más cortos, probablemente porque incluyen lenguaje coloquial rápido.")

# --- SECCIÓN 3: WORD CLOUDS ---
elif opcion == "Nubes de Palabras":
    st.header("3. Análisis Léxico: ¿De qué habla la gente?")
    st.write("Visualizamos las palabras más frecuentes tras limpiar URLs, menciones y ruido.")
    
    texto_desastre = " ".join(df[df['target'] == 1]['text_clean'].dropna())
    texto_normal = " ".join(df[df['target'] == 0]['text_clean'].dropna())
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Emergencia (Target 1)")
        wc_des = WordCloud(width=500, height=400, background_color='white', colormap='Reds').generate(texto_desastre)
        fig, ax = plt.subplots()
        ax.imshow(wc_des, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)
        
    with col2:
        st.subheader("Normal (Target 0)")
        wc_norm = WordCloud(width=500, height=400, background_color='white', colormap='Blues').generate(texto_normal)
        fig, ax = plt.subplots()
        ax.imshow(wc_norm, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)
        
    st.warning("Insight Analítico:\n\nEn la clase de desastres dominan entidades geográficas y eventos claros (ej. California, fire, hiroshima, suicide bomber). En contraste, la clase normal está dominada por verbos comunes y vocabulario cotidiano (ej. like, get, new). Esto confirma que el vocabulario es una característica altamente discriminativa para el modelo.")

# --- SECCIÓN 4: MODELO ---
elif opcion == "Resultados del Modelo":
    st.header("4. Rendimiento del Modelo Base")
    st.write("Entrenamos un clasificador clásico de Regresión Logística con TF-IDF (5000 features) para establecer nuestro punto de partida.")
    
    st.markdown("### Métricas Clave")
    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy General", "79.83%", "Casi 80% de acierto")
    col2.metric("Precisión (Clase 1)", "83.0%", "Pocos falsos positivos")
    col3.metric("Recall (Clase 1)", "66.0%", "Faltan por detectar")
    
    st.markdown("---")
    st.info("Conclusión y Próximos Pasos:\n\nNuestro modelo base es muy conservador: cuando dice que hay un desastre, suele tener razón (83% de precisión). Sin embargo, se le escapan algunos desastres reales (Recall del 66%). \n\nRecomendación: Para mejorar este Recall en futuras iteraciones, se recomienda probar arquitecturas de Deep Learning (como redes LSTM o modelos Transformer como BERT) que puedan capturar el sarcasmo y el contexto de las palabras, superando las limitaciones de la vectorización estática de TF-IDF.")