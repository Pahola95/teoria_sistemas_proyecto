"""
Seccion 2: Filtro aplicado por el usuario (sistema + explicacion).
"""

import numpy as np
import streamlit as st

from procesamiento import imagen as mod_imagen
from procesamiento.catalogo import CATALOGO_FILTROS, aplicar_filtro, es_filtro_de_bordes


def mostrar(imagen_gris, nombre_filtro):
    """
    Dibuja la seccion del filtro seleccionado.

    Retorna la imagen de salida visualizable (para reutilizar en la seccion
    de comparacion).
    """
    st.header("2. Filtro aplicado (sistema)")

    info_filtro = CATALOGO_FILTROS[nombre_filtro]
    imagen_filtrada = aplicar_filtro(imagen_gris, nombre_filtro)

    # Explicacion general de la convolucion (expandible).
    with st.expander("¿Que es la convolucion 2D? (formula general)"):
        st.markdown(
            "La convolucion desliza el kernel h sobre la imagen x. En cada "
            "posicion multiplica el kernel por la vecindad de pixeles y suma "
            "todos los productos; ese numero es el pixel de salida:"
        )
        st.latex(r"y[m,n] = \sum_{i}\sum_{j} h[i,j]\; x[m-i,\; n-j]")
        st.caption(
            "El kernel h es la respuesta al impulso del sistema. Cambiando "
            "sus valores, el mismo procedimiento sirve para suavizar, realzar "
            "o detectar bordes."
        )

    # Visualizacion del resultado.
    col_imagen, col_info = st.columns([2, 1])

    with col_imagen:
        if es_filtro_de_bordes(nombre_filtro) or "altas" in info_filtro["tipo"].lower():
            salida_visual = mod_imagen.normalizar_para_mostrar(imagen_filtrada)
        else:
            salida_visual = mod_imagen.recortar_a_uint8(imagen_filtrada)
        st.image(
            salida_visual,
            caption=f"Salida del sistema: {nombre_filtro}",
            use_container_width=True,
        )

    with col_info:
        st.markdown(f"**Tipo de sistema:** {info_filtro['tipo']}")

        # Formula especifica del filtro.
        st.markdown("**Formula del filtro:**")
        st.latex(info_filtro["formula"])

        # Kernel (solo para convolucion espacial).
        if info_filtro["metodo"] == "convolucion":
            st.markdown("**Respuesta al impulso (kernel) h[m, n]:**")
            st.code(
                np.array2string(info_filtro["kernel"], precision=3),
                language="text",
            )
            st.caption(
                "El kernel es la matriz que se desliza sobre la imagen. Sus "
                "valores definen el comportamiento del sistema."
            )
        elif info_filtro["metodo"] == "gradiente":
            st.caption(
                "Combina los kernels Sobel horizontal (Gx) y vertical (Gy) "
                "en un solo mapa de bordes."
            )
        elif info_filtro["metodo"] == "frecuencia":
            st.caption(
                "No usa kernel espacial: el sistema actua multiplicando el "
                "espectro de Fourier por una mascara H(u, v)."
            )

        st.markdown("**Explicacion tecnica:**")
        st.info(info_filtro["explicacion"])

    return salida_visual
