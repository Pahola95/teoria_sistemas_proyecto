"""
Seccion 3: Comparacion lado a lado de pasa bajas, pasa altas y bordes.
"""

import streamlit as st

from procesamiento import imagen as mod_imagen
from procesamiento.convolucion import convolucion_2d
from procesamiento.kernels import kernel_gaussiano, kernel_enfoque
from procesamiento.catalogo import magnitud_gradiente


def mostrar(imagen_gris):
    """Dibuja los tres tipos de filtro requeridos, aplicados a la misma entrada."""
    st.header("3. Pasa bajas, pasa altas y deteccion de bordes")
    st.markdown(
        "Comparacion de los tres tipos de sistema requeridos, aplicados a "
        "la misma senal de entrada."
    )

    resultado_pasa_bajas = convolucion_2d(imagen_gris, kernel_gaussiano(5, 1.0))
    resultado_pasa_altas = convolucion_2d(imagen_gris, kernel_enfoque())
    resultado_bordes = magnitud_gradiente(imagen_gris)

    col_bajas, col_altas, col_bordes = st.columns(3)

    with col_bajas:
        st.image(
            mod_imagen.recortar_a_uint8(resultado_pasa_bajas),
            caption="Pasa bajas (Gaussiano)",
            use_container_width=True,
        )
        st.caption("Atenua altas frecuencias: suaviza y reduce el ruido.")

    with col_altas:
        st.image(
            mod_imagen.recortar_a_uint8(resultado_pasa_altas),
            caption="Pasa altas (Enfoque)",
            use_container_width=True,
        )
        st.caption("Amplifica altas frecuencias: realza bordes y detalles.")

    with col_bordes:
        st.image(
            mod_imagen.normalizar_para_mostrar(resultado_bordes),
            caption="Bordes (Sobel: |G|)",
            use_container_width=True,
        )
        st.caption("Magnitud del gradiente: marca los contornos de la imagen.")
