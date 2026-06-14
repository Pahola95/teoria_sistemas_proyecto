"""
Seccion 5: Comparacion entrada -> sistema -> salida.
"""

import streamlit as st

from procesamiento.catalogo import CATALOGO_FILTROS


def _descripcion_operacion(info_filtro):
    """Describe la operacion del sistema segun su metodo."""
    metodo = info_filtro["metodo"]
    if metodo == "convolucion":
        return (
            "La salida se obtiene por **convolucion** de la entrada con la "
            "respuesta al impulso del sistema: y[m, n] = x[m, n] * h[m, n]."
        )
    if metodo == "gradiente":
        return (
            "La salida es la **magnitud del gradiente**, combinando dos "
            "convoluciones (Sobel X y Sobel Y): |G| = sqrt(Gx² + Gy²)."
        )
    if metodo == "frecuencia":
        return (
            "El sistema actua en el **dominio de la frecuencia**: se "
            "transforma la entrada con la FFT, se enmascara su espectro y se "
            "regresa al dominio espacial con la transformada inversa."
        )
    return ""


def mostrar(imagen_rgb, salida_visual, nombre_filtro):
    """Dibuja la comparacion entrada → sistema → salida."""
    st.header("5. Comparacion: entrada → sistema → salida")

    info_filtro = CATALOGO_FILTROS[nombre_filtro]

    st.markdown(
        "Visión de conjunto del modelo de Teoria de Sistemas aplicado al "
        f"filtro seleccionado (**{nombre_filtro}**). De izquierda a derecha: "
        "la señal que entra, el sistema que la transforma y la señal que sale."
    )

    col_entrada, col_sistema, col_salida = st.columns(3)

    with col_entrada:
        st.image(
            imagen_rgb,
            caption="ENTRADA  x[m, n]",
            use_container_width=True,
        )
        st.caption(
            "Señal de entrada: la imagen original cargada por el usuario, "
            "sin ningun procesamiento."
        )

    with col_sistema:
        st.markdown("#### ➡️ SISTEMA ➡️")
        st.markdown(f"**{nombre_filtro}**")
        st.markdown(f"Tipo: {info_filtro['tipo']}")
        st.caption(_descripcion_operacion(info_filtro))

    with col_salida:
        st.image(
            salida_visual,
            caption="SALIDA  y[m, n]",
            use_container_width=True,
        )
        st.caption(
            "Señal de salida: la imagen ya transformada por el sistema "
            "seleccionado."
        )

    st.success(
        "**Explicacion tecnica de la comparacion.** "
        + _descripcion_operacion(info_filtro).replace("**", "")
        + " La entrada y la salida son la misma señal antes y despues de "
        "atravesar el sistema, que es justamente el modelo entrada-sistema-"
        "salida de la Teoria de Sistemas."
    )
