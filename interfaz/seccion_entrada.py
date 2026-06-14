"""
Seccion 1: Señal de entrada (imagen original y escala de grises).
"""

import streamlit as st

from procesamiento import imagen as mod_imagen


def mostrar(imagen_rgb, imagen_gris):
    """Dibuja la seccion de la señal de entrada."""
    st.header("1. Señal de entrada")
    col_color, col_gris = st.columns(2)

    with col_color:
        st.image(
            imagen_rgb,
            caption="Imagen original (RGB)",
            use_container_width=True,
        )
        st.caption(
            "Señal de entrada en color. Cada pixel tiene tres componentes "
            "(rojo, verde, azul)."
        )

    with col_gris:
        st.image(
            mod_imagen.recortar_a_uint8(imagen_gris),
            caption="Escala de grises",
            use_container_width=True,
        )
        st.caption(
            "Señal bidimensional de intensidad x[m, n]. Se obtiene combinando "
            "los tres canales de color con la formula de luminancia:"
        )
        st.latex(r"Y = 0.299\,R + 0.587\,G + 0.114\,B")
        st.caption(
            "Los pesos reflejan la sensibilidad del ojo humano: percibe mas "
            "el verde que el rojo, y mas el rojo que el azul. Sobre esta unica "
            "señal 2D es donde se aplican todos los filtros."
        )
