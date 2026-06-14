"""
Modulo de analisis espectral mediante la Transformada de Fourier 2D.

La Transformada de Fourier descompone la imagen (señal en el dominio del
espacio) en sus componentes de frecuencia. Permite ver "de que esta hecha"
la señal:

- El centro del espectro representa las BAJAS frecuencias (zonas suaves,
  el tono general de la imagen).
- Los extremos representan las ALTAS frecuencias (bordes, detalles finos,
  texturas y ruido).

Ademas del espectro, este modulo permite FILTRAR en el dominio de la
frecuencia: enmascarando el espectro se construyen filtros pasa bajas y
pasa altas "ideales", una forma alternativa (no por convolucion espacial)
de aplicar un sistema sobre la señal.

--------------------------------------------------------------------------
FUNDAMENTO MATEMATICO
--------------------------------------------------------------------------
Para una imagen f(x, y) de tamano M x N, la Transformada Discreta de
Fourier 2D (DFT) se define como:

                 M-1 N-1
    F(u, v)  =   SUM SUM  f(x, y) * exp(-j*2*pi*(u*x/M + v*y/N))
                 x=0 y=0

donde:
    - f(x, y)  es la intensidad del pixel en la posicion (x, y).
    - F(u, v)  es un numero COMPLEJO que indica cuanta "presencia" tiene
               la frecuencia (u, v) en la imagen.
    - u, v     son las frecuencias espaciales en cada eje.
    - j        es la unidad imaginaria.

La transformada inversa (IDFT) reconstruye la imagen a partir del espectro:

                      1    M-1 N-1
    f(x, y)  =  --------- SUM SUM  F(u, v) * exp(+j*2*pi*(u*x/M + v*y/N))
                  M*N     u=0 v=0

En la practica NO calculamos estas sumas a mano: usamos la FFT (Fast Fourier
Transform), un algoritmo que computa exactamente la misma DFT pero de forma
mucho mas rapida. NumPy la implementa en np.fft.fft2 (directa) y
np.fft.ifft2 (inversa).

De cada F(u, v) complejo obtenemos dos datos:
    - Magnitud:  |F(u, v)| = sqrt(Re^2 + Im^2)   -> "cuanta" frecuencia hay.
    - Fase:      atan2(Im, Re)                   -> "donde" esta esa frecuencia.
El espectro que mostramos es la MAGNITUD, que es la parte intuitiva de ver.
"""

import numpy as np


def espectro_magnitud(imagen_gris):
    """
    Calcula el espectro de magnitud de la Transformada de Fourier 2D.

    Que hace, paso a paso (y que devuelve cada operacion):

    1. np.fft.fft2(imagen)  -> aplica la DFT 2D.
       Entra: matriz real (alto, ancho) con las intensidades.
       Sale:  matriz COMPLEJA del mismo tamano, F(u, v). El valor en la
              esquina superior izquierda [0, 0] es la "componente DC"
              (frecuencia cero = brillo promedio de la imagen).

    2. np.fft.fftshift(F)   -> reordena el espectro.
       Por defecto la FFT deja la frecuencia cero en la esquina. fftshift
       la mueve al CENTRO, que es la forma estandar de visualizar: bajas
       frecuencias en el centro y altas hacia los bordes.
       Entra y sale: matriz compleja del mismo tamano, solo reordenada.

    3. np.abs(F)            -> magnitud |F(u, v)| = sqrt(Re^2 + Im^2).
       Entra: matriz compleja. Sale: matriz REAL no negativa.

    4. np.log1p(magnitud)   -> aplica log(1 + |F|).
       La componente DC suele ser miles de veces mayor que el resto; sin el
       logaritmo solo veriamos un punto blanco en el centro y todo lo demas
       negro. El log comprime el rango para que el espectro sea visible.
       Entra: matriz real. Sale: matriz real (valores chicos, ~0 a ~15).

    Parametros
    ----------
    imagen_gris : numpy.ndarray
        Señal de entrada 2D en escala de grises (alto, ancho), tipo float.

    Retorna
    -------
    numpy.ndarray
        Espectro de magnitud en escala logaritmica (matriz 2D de floats),
        listo para visualizar con un mapa de color. Mismo tamano que la
        entrada.
    """
    # 1. Transformada de Fourier 2D: del dominio espacial al de frecuencia.
    #    Resultado: matriz de numeros complejos F(u, v).
    espectro_complejo = np.fft.fft2(imagen_gris)

    # 2. Centramos el componente de frecuencia cero (DC) en la mitad.
    #    Resultado: misma matriz compleja, reordenada para visualizar.
    espectro_centrado = np.fft.fftshift(espectro_complejo)

    # 3. Magnitud del espectro (modulo del numero complejo): |F| = sqrt(Re^2+Im^2).
    #    Resultado: matriz real no negativa.
    espectro_magnitud_lineal = np.abs(espectro_centrado)

    # 4. Escala logaritmica log(1 + |F|) para poder visualizar el rango.
    #    Resultado: matriz real con valores comprimidos.
    espectro_log = np.log1p(espectro_magnitud_lineal)
    return espectro_log


def _mascara_circular(forma, radio, pasa_altas=False):
    """
    Construye una mascara circular centrada para filtrar en frecuencia.

    Parametros
    ----------
    forma : tuple
        Forma (alto, ancho) de la imagen.
    radio : float
        Radio del circulo en pixeles, medido desde el centro del espectro.
    pasa_altas : bool
        Si es False (por defecto) la mascara deja pasar el interior del
        circulo (PASA BAJAS). Si es True deja pasar el exterior (PASA ALTAS).

    Retorna
    -------
    numpy.ndarray
        Mascara 2D de unos y ceros con la forma indicada.
    """
    alto, ancho = forma
    centro_y, centro_x = alto // 2, ancho // 2

    # Distancia de cada punto (u, v) al centro del espectro (frecuencia cero).
    coords_y, coords_x = np.ogrid[:alto, :ancho]
    distancia_al_centro = np.sqrt(
        (coords_y - centro_y) ** 2 + (coords_x - centro_x) ** 2
    )

    if pasa_altas:
        # Bloquea el centro (bajas) y deja pasar los extremos (altas).
        return (distancia_al_centro > radio).astype(np.float64)
    # Deja pasar el centro (bajas) y bloquea los extremos (altas).
    return (distancia_al_centro <= radio).astype(np.float64)


def _filtrar_en_frecuencia(imagen_gris, fraccion, pasa_altas):
    """
    Aplica un filtro ideal en el dominio de la frecuencia.

    Idea de fondo: por el teorema de convolucion, filtrar = multiplicar en
    frecuencia. En lugar de convolucionar en el espacio, transformamos la
    imagen, MULTIPLICAMOS su espectro por una mascara (1 = dejar pasar,
    0 = bloquear) y regresamos al espacio. La operacion clave es:

        G(u, v) = F(u, v) * H(u, v)

    donde F es el espectro de la imagen y H es la mascara (el "sistema" en
    frecuencia).

    Pasos y resultados intermedios:

    1. fft2 + fftshift  -> espectro complejo F(u, v) centrado.
    2. _mascara_circular -> matriz H de 0 y 1 (que frecuencias pasan).
    3. F * H            -> espectro filtrado (anula las frecuencias no deseadas).
    4. ifftshift + ifft2 -> vuelve al dominio espacial. El resultado es
                            complejo por redondeo, pero su parte imaginaria es
                            ~0, asi que devolvemos solo la parte real.

    Parametros
    ----------
    imagen_gris : numpy.ndarray
        Señal de entrada 2D en escala de grises.
    fraccion : float
        Radio de corte como fraccion de la dimension menor de la imagen
        (por ejemplo 0.12 = 12 %). Define la frecuencia de corte: cuanto
        mayor, mas frecuencias deja pasar el pasa bajas.
    pasa_altas : bool
        True para pasa altas, False para pasa bajas.

    Retorna
    -------
    numpy.ndarray
        Imagen filtrada (parte real), matriz 2D de valores reales sin
        normalizar, del mismo tamano que la entrada.
    """
    # 1. Pasamos la señal al dominio de la frecuencia y centramos el DC.
    #    Resultado: espectro complejo F(u, v) centrado.
    espectro_centrado = np.fft.fftshift(np.fft.fft2(imagen_gris))

    # 2. Construimos la mascara H segun el radio de corte deseado.
    #    Resultado: matriz de 0 y 1 del tamano de la imagen.
    radio_corte = fraccion * min(imagen_gris.shape)
    mascara = _mascara_circular(imagen_gris.shape, radio_corte, pasa_altas)

    # 3. Multiplicamos: G = F * H. Las frecuencias con mascara 0 se anulan.
    #    Resultado: espectro complejo filtrado.
    espectro_filtrado = espectro_centrado * mascara

    # 4. Volvemos al dominio espacial: deshacemos el shift y aplicamos la
    #    transformada inversa. Resultado: imagen reconstruida (compleja);
    #    tomamos la parte real porque la imaginaria es ruido de redondeo.
    imagen_filtrada = np.fft.ifft2(np.fft.ifftshift(espectro_filtrado))
    return np.real(imagen_filtrada)


def pasa_bajas_frecuencia(imagen_gris, fraccion=0.12):
    """
    Filtro PASA BAJAS ideal en frecuencia.

    Conserva solo las frecuencias cercanas al centro del espectro (bajas) y
    elimina las altas. El resultado es una imagen suavizada. Equivale, en el
    dominio espacial, a un sistema que difumina los detalles finos.
    """
    return _filtrar_en_frecuencia(imagen_gris, fraccion, pasa_altas=False)


def pasa_altas_frecuencia(imagen_gris, fraccion=0.12):
    """
    Filtro PASA ALTAS ideal en frecuencia.

    Elimina las frecuencias cercanas al centro (bajas) y conserva las altas.
    El resultado resalta los bordes y los detalles finos, dejando casi negras
    las zonas de intensidad constante.
    """
    return _filtrar_en_frecuencia(imagen_gris, fraccion, pasa_altas=True)


def reconstruir_desde_fourier(imagen_gris):
    """
    Verifica la transformada inversa: vuelve del dominio de frecuencia al
    espacial. Si todo es correcto, recupera la imagen original.

    Sirve como demostracion didactica de que la FFT no pierde informacion:
    la imagen y su espectro son dos representaciones de la misma señal.

    Parametros
    ----------
    imagen_gris : numpy.ndarray
        Señal de entrada 2D en escala de grises.

    Retorna
    -------
    numpy.ndarray
        Imagen reconstruida (parte real), practicamente identica a la entrada.
    """
    transformada = np.fft.fft2(imagen_gris)
    imagen_reconstruida = np.fft.ifft2(transformada)
    # La parte imaginaria es ~0 por errores de redondeo; tomamos la real.
    return np.real(imagen_reconstruida)
