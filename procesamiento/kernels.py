"""
Modulo de definicion de kernels.

Responsabilidad unica: construir las matrices (respuestas al impulso) de cada
tipo de filtro. No aplica nada, no conoce la interfaz ni el catalogo.

Cada kernel es la "identidad" de un sistema LTI: define completamente su
comportamiento sobre cualquier senal de entrada.
"""

import numpy as np


def kernel_promedio(tamano=3):
    """
    Kernel de suavizado por promedio (filtro PASA BAJAS).

    Todos los coeficientes son iguales y suman 1.
    """
    return np.ones((tamano, tamano), dtype=np.float64) / (tamano * tamano)


def kernel_gaussiano(tamano=5, sigma=1.0):
    """
    Kernel gaussiano (filtro PASA BAJAS suave).

    Campana de Gauss: el centro pesa mas que los extremos.
    """
    centro = tamano // 2
    kernel = np.zeros((tamano, tamano), dtype=np.float64)
    for fila in range(tamano):
        for col in range(tamano):
            desplazamiento_y = fila - centro
            desplazamiento_x = col - centro
            kernel[fila, col] = np.exp(
                -(desplazamiento_x**2 + desplazamiento_y**2) / (2.0 * sigma**2)
            )
    return kernel / kernel.sum()


def kernel_enfoque():
    """
    Kernel de enfoque / sharpening (filtro PASA ALTAS).

    Refuerza el pixel central y resta los vecinos.
    """
    return np.array([
        [0, -1,  0],
        [-1, 5, -1],
        [0, -1,  0],
    ], dtype=np.float64)


def kernel_sobel_horizontal():
    """
    Filtro Sobel horizontal (DETECCION DE BORDES).

    Aproxima la derivada en el eje X.
    """
    return np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1],
    ], dtype=np.float64)


def kernel_sobel_vertical():
    """
    Filtro Sobel vertical (DETECCION DE BORDES).

    Aproxima la derivada en el eje Y.
    """
    return np.array([
        [-1, -2, -1],
        [0,  0,  0],
        [1,  2,  1],
    ], dtype=np.float64)


def kernel_laplaciano():
    """
    Filtro Laplaciano (DETECCION DE BORDES / PASA ALTAS).

    Aproxima la segunda derivada. Coeficientes suman 0.
    """
    return np.array([
        [0,  1, 0],
        [1, -4, 1],
        [0,  1, 0],
    ], dtype=np.float64)
