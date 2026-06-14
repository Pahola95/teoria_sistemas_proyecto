"""
Seccion 4: Analisis espectral con la Transformada de Fourier.
"""

import matplotlib.pyplot as plt
import streamlit as st

from procesamiento import fourier as mod_fourier


def mostrar(imagen_gris):
    """Dibuja el espectro de Fourier con su explicacion y formulas."""
    st.header("4. Analisis espectral: Transformada de Fourier")

    espectro = mod_fourier.espectro_magnitud(imagen_gris)

    col_espectro, col_explicacion = st.columns([1, 1])

    with col_espectro:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(espectro, cmap="inferno")
        ax.set_title("Espectro de magnitud (log)", fontsize=10)
        ax.axis("off")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_explicacion:
        st.markdown("**Que representa el espectro**")
        st.markdown(
            "La Transformada de Fourier 2D descompone la imagen en sus "
            "frecuencias espaciales. Su formula es:"
        )
        st.latex(
            r"F(u,v) = \sum_{x=0}^{M-1}\sum_{y=0}^{N-1} f(x,y)\;"
            r"e^{-j\,2\pi\left(\frac{ux}{M} + \frac{vy}{N}\right)}"
        )
        st.markdown(
            "Cada F(u, v) es un numero complejo. De el se muestra la "
            "**magnitud** (cuanta presencia tiene esa frecuencia):"
        )
        st.latex(r"|F(u,v)| = \sqrt{\operatorname{Re}^2 + \operatorname{Im}^2}")
        st.info(
            "Como leer la imagen del espectro:\n\n"
            "- **Centro:** bajas frecuencias (zonas suaves, tono general).\n"
            "- **Extremos:** altas frecuencias (bordes, detalles, texturas).\n\n"
            "Una imagen con muchos detalles muestra mas energia lejos del "
            "centro; una imagen borrosa concentra la energia en el centro. "
            "Se muestra en escala logaritmica log(1+|F|) porque el valor "
            "central es miles de veces mayor que el resto."
        )
