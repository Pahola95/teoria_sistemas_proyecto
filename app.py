"""
SIGMA Vision - Analizador visual de senales 2D
==============================================

Proyecto Final - Curso de Teoria de Sistemas
Universidad de Occidente, Extension Montsequieu

Punto de entrada de la aplicacion. Este archivo solo coordina:
1. Configuracion de la pagina.
2. Barra lateral (carga de imagen y selector de filtro).
3. Invocacion de cada seccion de la interfaz en orden.

La logica de procesamiento vive en el paquete 'procesamiento/'.
La logica de presentacion vive en el paquete 'interfaz/'.

Ejecutar con:   streamlit run app.py
"""

import streamlit as st

from procesamiento import imagen as mod_imagen
from procesamiento.catalogo import CATALOGO_FILTROS
from interfaz import (
    seccion_entrada,
    seccion_filtro,
    seccion_comparacion_tipos,
    seccion_fourier,
    seccion_sistema,
)


# ---------------------------------------------------------------------------
# CONFIGURACION DE PAGINA
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SIGMA Vision",
    page_icon="🔬",
    layout="wide",
)

# ===========================================================================
# INTEGRANTES DEL GRUPO (rellenar con los 4 nombres).
# ===========================================================================
INTEGRANTES = [
    "Integrante 1: Joselynne Pahola Ponsoy Santos   2304002010",
    "Integrante 2: Michael Zain de León Garrido     2304002021",
    "Integrante 3: Ronald Denilson Escalante Melgar 2304002043",
    "Integrante 4: Allan Rodrigo Hernández López    2204002016",
]


# ---------------------------------------------------------------------------
# BARRA LATERAL
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🔬 SIGMA Vision")
    st.caption("Analizador visual de senales 2D")
    st.markdown("**Teoria de Sistemas**")
    st.markdown("Universidad de Occidente")
    st.divider()

    st.subheader("Integrantes")
    for nombre in INTEGRANTES:
        st.write(f"- {nombre}")
    st.divider()

    st.subheader("1. Cargar imagen")
    archivo = st.file_uploader(
        "Sube una imagen (JPG, JPEG o PNG)",
        type=["jpg", "jpeg", "png"],
    )

    st.subheader("2. Elegir filtro")
    nombre_filtro = st.selectbox(
        "Filtro a aplicar (sistema)",
        list(CATALOGO_FILTROS.keys()),
    )

    st.caption(
        "El sistema no almacena las imagenes: todo el procesamiento "
        "ocurre en memoria durante la sesion."
    )


# ---------------------------------------------------------------------------
# ENCABEZADO
# ---------------------------------------------------------------------------
st.title("SIGMA Vision: la imagen como senal bidimensional")
st.markdown(
    "Este es el modelo de **Teoria de Sistemas** aplicado a una imagen: "
    "la imagen es la **senal de entrada**, el filtro es el **sistema** y "
    "el resultado es la **senal de salida**."
)
st.latex(
    r"x[m,n] \;\longrightarrow\; \boxed{\,h[m,n]\,} "
    r"\;\longrightarrow\; y[m,n] = x[m,n] \ast h[m,n]"
)
st.caption(
    "x[m,n] = imagen de entrada · h[m,n] = respuesta al impulso del "
    "sistema (kernel del filtro) · y[m,n] = imagen de salida · "
    "el simbolo ∗ denota convolucion."
)


# ---------------------------------------------------------------------------
# CONTENIDO PRINCIPAL
# ---------------------------------------------------------------------------
if archivo is None:
    st.info("👈 Sube una imagen en la barra lateral para comenzar el analisis.")
    st.markdown(
        "#### Que vas a ver al cargar una imagen\n"
        "1. **Imagen original** (senal de entrada en color).\n"
        "2. **Escala de grises** (senal de intensidad 2D).\n"
        "3. **Imagen filtrada** por convolucion (salida del sistema).\n"
        "4. **Pasa bajas, pasa altas y deteccion de bordes**.\n"
        "5. **Espectro de Fourier** (analisis en frecuencia).\n"
        "6. **Comparacion** entrada → sistema → salida."
    )
else:
    # Preparacion de la senal.
    imagen_rgb = mod_imagen.cargar_imagen(archivo)
    imagen_gris = mod_imagen.a_escala_de_grises(imagen_rgb)

    # Secciones de la interfaz (cada una en su propio modulo).
    seccion_entrada.mostrar(imagen_rgb, imagen_gris)
    salida_visual = seccion_filtro.mostrar(imagen_gris, nombre_filtro)
    seccion_comparacion_tipos.mostrar(imagen_gris)
    seccion_fourier.mostrar(imagen_gris)
    seccion_sistema.mostrar(imagen_rgb, salida_visual, nombre_filtro)
