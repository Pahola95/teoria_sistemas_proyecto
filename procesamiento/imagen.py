"""
Modulo de carga y preparacion de la imagen de entrada.

En terminos de Teoria de Sistemas, este modulo se encarga de obtener la
"señal de entrada" x[m, n]: una imagen digital que representamos como una
matriz bidimensional de valores de intensidad.
"""

import numpy as np
from PIL import Image


def cargar_imagen(archivo):
    """
    Carga una imagen desde un archivo (subido por el usuario o ruta local).

    Parametros
    ----------
    archivo : objeto tipo archivo o ruta
        Imagen en formato JPG, JPEG o PNG.

    Retorna
    -------
    numpy.ndarray
        Imagen RGB como arreglo de enteros sin signo (0-255),
        con forma (alto, ancho, 3).
    """
    # PIL abre la imagen y la convertimos a RGB para tener siempre 3 canales.
    imagen_pil = Image.open(archivo).convert("RGB")
    return np.array(imagen_pil)


def a_escala_de_grises(imagen_rgb):
    """
    Convierte una imagen RGB a escala de grises.

    Tratamos la imagen como una señal bidimensional de una sola componente.
    Se usa la combinacion lineal estandar (luminancia ITU-R BT.601):

        Y = 0.299 R + 0.587 G + 0.114 B

    Estos pesos reflejan la sensibilidad del ojo humano a cada color.

    Parametros
    ----------
    imagen_rgb : numpy.ndarray
        Imagen RGB con forma (alto, ancho, 3).

    Retorna
    -------
    numpy.ndarray
        Matriz 2D (alto, ancho) de tipo float con valores en [0, 255].
    """
    # Separamos los tres canales de color.
    canal_rojo = imagen_rgb[:, :, 0].astype(np.float64)
    canal_verde = imagen_rgb[:, :, 1].astype(np.float64)
    canal_azul = imagen_rgb[:, :, 2].astype(np.float64)

    # Combinacion lineal ponderada -> señal de intensidad 2D.
    imagen_gris = 0.299 * canal_rojo + 0.587 * canal_verde + 0.114 * canal_azul
    return imagen_gris


def normalizar_para_mostrar(matriz):
    """
    Normaliza una matriz a enteros 0-255 para poder visualizarla.

    Despues de aplicar filtros, los valores pueden salirse del rango [0, 255]
    o volverse negativos (por ejemplo en deteccion de bordes). Esta funcion
    reescala linealmente la señal para que pueda mostrarse como imagen.

    Parametros
    ----------
    matriz : numpy.ndarray
        Matriz 2D con valores reales cualesquiera.

    Retorna
    -------
    numpy.ndarray
        Matriz 2D de tipo uint8 (0-255).
    """
    matriz = matriz.astype(np.float64)
    valor_minimo = matriz.min()
    valor_maximo = matriz.max()

    # Evitamos division por cero si la imagen es totalmente plana.
    if valor_maximo - valor_minimo < 1e-12:
        return np.zeros_like(matriz, dtype=np.uint8)

    # Reescalado lineal al rango [0, 255].
    matriz_normalizada = (matriz - valor_minimo) / (valor_maximo - valor_minimo) * 255.0
    return matriz_normalizada.astype(np.uint8)


def recortar_a_uint8(matriz):
    """
    Limita los valores al rango [0, 255] sin reescalar (clipping).

    Util para filtros como el suavizado o el realce, donde queremos
    conservar el brillo original y solo recortar lo que se desborda.

    Parametros
    ----------
    matriz : numpy.ndarray
        Matriz 2D de valores reales.

    Retorna
    -------
    numpy.ndarray
        Matriz 2D de tipo uint8 (0-255).
    """
    return np.clip(matriz, 0, 255).astype(np.uint8)
