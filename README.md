# 🔬 SIGMA Vision

Analizador visual de señales 2D mediante convolución, filtros y análisis espectral.

**Curso:** Teoría de Sistemas  
**Universidad de Occidente** — Extensión Montsequieu

---

## Instalación y ejecución

### Requisitos

- Python 3.10 o superior

### Pasos (solo la primera vez)

```bash
# 1. Crear el entorno virtual
python3 -m venv venv

# 2. Activarlo
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 3. Instalar las dependencias
pip install -r requirements.txt
```

### Ejecutar la aplicación

```bash
source venv/bin/activate        # si no está activado
streamlit run app.py
```
o bien 

```bash
./venv/bin/streamlit run app.py
```


Se abrirá el navegador en `http://localhost:8501`. Para detenerla: `Ctrl + C` en la terminal.

---

## Estructura del proyecto

```
├── app.py                          # Punto de entrada (coordina la interfaz)
├── requirements.txt                # Dependencias (para recrear el venv)
├── procesamiento/                  # Lógica de procesamiento de señales
│   ├── imagen.py                   # Carga y conversión a escala de grises
│   ├── convolucion.py              # Operación de convolución 2D
│   ├── kernels.py                  # Definición de los 9 kernels
│   ├── fourier.py                  # Espectro y filtrado en frecuencia
│   └── catalogo.py                 # Catálogo de filtros + función aplicar_filtro
├── interfaz/                       # Secciones de la interfaz (Streamlit)
│   ├── seccion_entrada.py          # Imagen original y escala de grises
│   ├── seccion_filtro.py           # Filtro seleccionado + fórmulas
│   ├── seccion_comparacion_tipos.py # Pasa bajas, pasa altas, bordes
│   ├── seccion_fourier.py          # Espectro de Fourier
│   └── seccion_sistema.py          # Comparación entrada→sistema→salida

```

---

## Tecnologías

- Python
- NumPy (convolución y FFT)
- Pillow (carga de imágenes)
- Matplotlib (visualización del espectro)
- Streamlit (interfaz web)
