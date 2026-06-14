"""
Modulo de convolucion 2D.

Responsabilidad unica: implementar la operacion de convolucion sobre una
señal bidimensional. No conoce filtros especificos, kernels ni la interfaz.

La convolucion es la operacion central de este proyecto. En Teoria de
Sistemas, el kernel h es la RESPUESTA AL IMPULSO del sistema LTI y la salida
se obtiene como:

    y[m, n] = x[m, n] * h[m, n]   (donde * denota convolucion)
"""

import numpy as np


def convolucion_2d(imagen_entrada, kernel):
    """
    Aplica la convolucion 2D de una imagen con un kernel.

    FORMULA:
        g(x, y) = SUM_i SUM_j  h(i, j) * f(x - i, y - j)

    El kernel h se voltea (volteo) y se desliza sobre la imagen f. En cada
    posicion se multiplica por la vecindad y se suman los productos: ese
    numero es el pixel de salida.

    IMPLEMENTACIÓN:
    1. Voltea el kernel en ambos ejes (convolucion verdadera, no correlacion).
    2. Rellena la imagen con ceros (relleno con ceros) para conservar el tamano.
    3. Acumula el aporte de cada coeficiente del kernel de forma vectorizada.

    Parametros
    ----------
    imagen_entrada : numpy.ndarray
        Señal de entrada 2D (alto, ancho), tipo float.
    kernel : numpy.ndarray
        Respuesta al impulso del sistema (matriz pequena).

    Retorna
    -------
    numpy.ndarray
        Señal de salida 2D del mismo tamano que la entrada. Los valores
        pueden ser negativos o mayores a 255 (se ajustan al visualizar).
    """
    imagen_entrada = imagen_entrada.astype(np.float64)

    # 1. Voltear el kernel: distingue convolucion de correlacion.
    kernel_volteado = np.flipud(np.fliplr(kernel))

    alto_kernel, ancho_kernel = kernel_volteado.shape
    margen_y = alto_kernel // 2
    margen_x = ancho_kernel // 2

    # 2. Rellenar los bordes con ceros para no perder tamano.
    imagen_con_bordes = np.pad(
        imagen_entrada,
        ((margen_y, margen_y), (margen_x, margen_x)),
        mode="constant",
    )

    imagen_salida = np.zeros_like(imagen_entrada)
    alto, ancho = imagen_entrada.shape

    # 3. Recorrer cada coeficiente del kernel y acumular su aporte.
    for fila in range(alto_kernel):
        for col in range(ancho_kernel):
            vecindad = imagen_con_bordes[fila:fila + alto, col:col + ancho]
            imagen_salida += kernel_volteado[fila, col] * vecindad

    return imagen_salida
