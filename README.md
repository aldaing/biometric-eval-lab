# Laboratorio de Análisis Biométrico (Verificación Facial 1:N)

Proyecto académico desarrollado para la Maestría en Ciberseguridad - 2026 PER 15358 7+1 UNIR. Esta herramienta proporciona un entorno de laboratorio para evaluar sistemas de verificación biométrica, medir tasas de error (FAR/FRR) y analizar ataques de suplantación (spoofing).

## 🧠 Cómo funciona el Algoritmo

El sistema utiliza un pipeline biométrico de última generación:

1. **Detección Facial (MTCNN):** Utiliza redes neuronales convolucionales en cascada (Multi-task Cascaded Convolutional Networks) para ubicar el rostro y los puntos de referencia (ojos, nariz, boca) con alta precisión, ignorando el ruido de fondo.
2. **Extracción de Características (Facenet):** El rostro detectado se redimensiona internamente a 160x160 píxeles y pasa por el modelo Facenet (creado por Google). Este modelo extrae un vector matemático único de 128 dimensiones (Embedding) que representa la geometría facial.
3. **Enrolamiento (Vector Maestro):** Al subir múltiples fotografías de referencia (ej. 30 fotos), el sistema extrae los vectores individuales y calcula un **Average Embedding** (Vector Promedio). Esto crea un perfil maestro altamente robusto frente a variaciones de iluminación, edad y poses.
4. **Verificación y Distancia Coseno:** Para evaluar una nueva fotografía de prueba, se extrae su vector de 128D y se calcula la **Distancia Coseno** contra el Vector Maestro. Si la distancia es menor o igual al umbral configurado (ej. 0.40), se declara una COINCIDENCIA (Alta similitud).

## 🛠️ Tecnologías Utilizadas

* **Python 3.12+**
* **Streamlit:** Para la interfaz gráfica interactiva del laboratorio.
* **DeepFace:** Framework que abstrae y orquesta los modelos MTCNN y Facenet.
* **OpenCV / NumPy:** Para pre-procesamiento y optimización de imágenes en memoria RAM, evitando cuellos de botella por resolución.
* **Pandas:** Para la generación de reportes tabulares y exportación de evidencias en formato CSV.

## 🚀 Instrucciones de Ejecución

### 1. Preparar el Entorno
Abre una terminal (PowerShell o CMD) en la carpeta raíz del proyecto y crea un entorno virtual:
```bash
python -m venv venv
```

### 2. Activar el Entorno Virtual
* **Windows:**
```bash
.\venv\Scripts\activate
```
* **Linux/Mac:**
```bash
source venv/bin/activate
```

### 3. Instalar Dependencias
Con el entorno activado `(venv)`, instala las librerías necesarias ejecutando:
```bash
pip install streamlit deepface opencv-python pandas tf-keras
```

### 4. Ejecutar la Aplicación
Lanza el laboratorio biométrico ejecutando:
```bash
streamlit run app/ui/main_app.py
```
*(Nota: La primera vez que inicies un análisis biométrico, el motor descargará automáticamente los pesos matemáticos pre-entrenados de MTCNN y Facenet. Esto solo ocurre una vez).*
