"""
Catalogo de filtros disponibles.

Responsabilidad unica: definir la metadata de cada filtro (nombre, tipo,
metodo, formula LaTeX, explicacion tecnica y referencia al kernel o funcion).
No procesa imagenes: solo describe los 9 filtros sugeridos y provee una
funcion unificada para aplicar cualquiera de ellos.
"""

import numpy as np

from .convolucion import convolucion_2d
from .kernels import (
    kernel_enfoque,
    kernel_gaussiano,
    kernel_laplaciano,
    kernel_promedio,
    kernel_sobel_horizontal,
    kernel_sobel_vertical,
)
from . import fourier


# ---------------------------------------------------------------------------
# CATALOGO
# ---------------------------------------------------------------------------
# Cada entrada define:
#   tipo       : clasificacion del sistema (pasa bajas, pasa altas, bordes).
#   metodo     : "convolucion", "gradiente" o "frecuencia".
#   kernel     : matriz del filtro (None si no aplica).
#   formula    : cadena LaTeX para mostrar en la interfaz.
#   explicacion: descripcion tecnica breve.

CATALOGO_FILTROS = {
    "Suavizado / Blur (promedio)": {
        "tipo": "Pasa bajas / Suavizado",
        "metodo": "convolucion",
        "kernel": kernel_promedio(5),
        "formula": r"y[m,n] = \frac{1}{9}\sum_{i=-1}^{1}\sum_{j=-1}^{1} x[m-i,\,n-j]",
        "explicacion": (
            "Promedia cada pixel con sus 8 vecinos (blur). Como sistema, deja "
            "pasar las bajas frecuencias y atenua las altas, por eso difumina "
            "los detalles y el ruido. La imagen de salida se ve mas suave. "
            "Todos los coeficientes del kernel valen 1/9 y suman 1, por eso el "
            "brillo general de la imagen no cambia."
        ),
    },
    "Gaussiano": {
        "tipo": "Pasa bajas / Suavizado",
        "metodo": "convolucion",
        "kernel": kernel_gaussiano(5, 1.0),
        "formula": r"h(i,j) = \frac{1}{2\pi\sigma^2}\, e^{-\frac{i^2 + j^2}{2\sigma^2}}",
        "explicacion": (
            "Suavizado ponderado por una campana de Gauss: el centro pesa "
            "mas que los bordes del kernel, segun la formula gaussiana de "
            "arriba (sigma controla el ancho de la campana). Atenua altas "
            "frecuencias de forma mas natural que el promedio simple, "
            "reduciendo el ruido sin crear artefactos bruscos."
        ),
    },
    "Enfoque / Sharpening": {
        "tipo": "Pasa altas / Realce",
        "metodo": "convolucion",
        "kernel": kernel_enfoque(),
        "formula": r"y[m,n] = 5\,x[m,n] - \big(x_{arriba}+x_{abajo}+x_{izq}+x_{der}\big)",
        "explicacion": (
            "Refuerza el pixel central (lo multiplica por 5) y le resta sus "
            "cuatro vecinos. Como sistema, amplifica las altas frecuencias "
            "(bordes y detalles), haciendo que la imagen se vea mas nitida. "
            "Es la operacion inversa al suavizado."
        ),
    },
    "Sobel horizontal": {
        "tipo": "Deteccion de bordes",
        "metodo": "convolucion",
        "kernel": kernel_sobel_horizontal(),
        "formula": r"G_x = x \ast \begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}",
        "explicacion": (
            "Aproxima la derivada de la imagen en el eje X (la tasa de cambio "
            "horizontal de la intensidad). Resalta los bordes verticales "
            "(cambios de intensidad de izquierda a derecha) y anula las zonas "
            "de intensidad constante, donde la derivada es cero."
        ),
    },
    "Sobel vertical": {
        "tipo": "Deteccion de bordes",
        "metodo": "convolucion",
        "kernel": kernel_sobel_vertical(),
        "formula": r"G_y = x \ast \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}",
        "explicacion": (
            "Aproxima la derivada de la imagen en el eje Y (la tasa de cambio "
            "vertical de la intensidad). Resalta los bordes horizontales "
            "(cambios de intensidad de arriba a abajo)."
        ),
    },
    "Laplaciano": {
        "tipo": "Deteccion de bordes / Pasa altas",
        "metodo": "convolucion",
        "kernel": kernel_laplaciano(),
        "formula": r"\nabla^2 x = \frac{\partial^2 x}{\partial m^2} + \frac{\partial^2 x}{\partial n^2}",
        "explicacion": (
            "Aproxima la segunda derivada (el Laplaciano) y detecta bordes en "
            "todas las direcciones a la vez. Sus coeficientes suman cero, por "
            "eso las zonas planas quedan oscuras y solo resaltan los cambios "
            "bruscos de intensidad."
        ),
    },
    "Pasa bajas (frecuencia)": {
        "tipo": "Pasa bajas / Filtrado en frecuencia",
        "metodo": "frecuencia",
        "kernel": None,
        "formula": r"G(u,v) = F(u,v)\cdot H(u,v),\quad H(u,v)=\begin{cases}1 & D(u,v)\le D_0\\ 0 & D(u,v) > D_0\end{cases}",
        "explicacion": (
            "Filtro aplicado directamente sobre el espectro de Fourier: la "
            "mascara H deja pasar (vale 1) solo las frecuencias dentro de un "
            "radio D0 alrededor del centro (las bajas) y elimina (vale 0) las "
            "de fuera (las altas). El resultado es una version suavizada de la "
            "imagen. Es la version 'ideal' del suavizado, en el dominio de la "
            "frecuencia en lugar del espacial."
        ),
    },
    "Pasa altas (frecuencia)": {
        "tipo": "Pasa altas / Filtrado en frecuencia",
        "metodo": "frecuencia",
        "kernel": None,
        "formula": r"G(u,v) = F(u,v)\cdot H(u,v),\quad H(u,v)=\begin{cases}0 & D(u,v)\le D_0\\ 1 & D(u,v) > D_0\end{cases}",
        "explicacion": (
            "Filtro aplicado sobre el espectro de Fourier: la mascara H "
            "elimina (vale 0) las frecuencias del centro (las bajas) y deja "
            "pasar (vale 1) las de los extremos (las altas). Resalta bordes y "
            "detalles, dejando casi negras las zonas de intensidad constante."
        ),
    },
    "Deteccion de bordes (Sobel combinado)": {
        "tipo": "Deteccion de bordes",
        "metodo": "gradiente",
        "kernel": None,
        "formula": r"|G| = \sqrt{G_x^{\,2} + G_y^{\,2}}",
        "explicacion": (
            "Combina los Sobel horizontal y vertical en la magnitud del "
            "gradiente. Para cada pixel toma las derivadas Gx y Gy y calcula "
            "la raiz de la suma de sus cuadrados. Detecta los bordes en "
            "cualquier direccion, produciendo un mapa de contornos completo."
        ),
    },
}


# ---------------------------------------------------------------------------
# FUNCIONES AUXILIARES
# ---------------------------------------------------------------------------

def magnitud_gradiente(imagen_entrada):
    """Combina Sobel horizontal y vertical: G = sqrt(Gx^2 + Gy^2)."""
    gradiente_x = convolucion_2d(imagen_entrada, kernel_sobel_horizontal())
    gradiente_y = convolucion_2d(imagen_entrada, kernel_sobel_vertical())
    return np.sqrt(gradiente_x**2 + gradiente_y**2)


def aplicar_filtro(imagen_gris, nombre_filtro):
    """
    Aplica un filtro del catalogo a la imagen segun su metodo.

    Parametros
    ----------
    imagen_gris : numpy.ndarray
        Senal de entrada 2D en escala de grises.
    nombre_filtro : str
        Clave existente en CATALOGO_FILTROS.

    Retorna
    -------
    numpy.ndarray
        Senal de salida 2D (valores reales, sin normalizar).
    """
    info_filtro = CATALOGO_FILTROS[nombre_filtro]
    metodo = info_filtro["metodo"]

    if metodo == "convolucion":
        return convolucion_2d(imagen_gris, info_filtro["kernel"])
    if metodo == "gradiente":
        return magnitud_gradiente(imagen_gris)
    if metodo == "frecuencia":
        if "altas" in info_filtro["tipo"].lower():
            return fourier.pasa_altas_frecuencia(imagen_gris)
        return fourier.pasa_bajas_frecuencia(imagen_gris)

    raise ValueError(f"Metodo de filtro desconocido: {metodo}")


def es_filtro_de_bordes(nombre_filtro):
    """Indica si un filtro produce un mapa de bordes (para normalizar al visualizar)."""
    return "bordes" in CATALOGO_FILTROS[nombre_filtro]["tipo"].lower()
