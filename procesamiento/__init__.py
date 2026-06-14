"""
Paquete de procesamiento de senales 2D para SIGMA Visión.

Estructura de responsabilidades:

- imagen      : carga de la imagen y conversion a escala de grises.
- convolucion : operacion de convolucion 2D (el motor matematico).
- kernels     : definicion de los kernels (respuestas al impulso).
- fourier     : analisis espectral y filtrado en frecuencia.
- catalogo    : metadata de los 9 filtros + funcion unificada de aplicacion.
"""

from . import imagen
from . import convolucion
from . import kernels
from . import fourier
from . import catalogo

__all__ = ["imagen", "convolucion", "kernels", "fourier", "catalogo"]
