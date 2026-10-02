import numpy as np
from deepface import DeepFace

def get_face_data(img_array):
    """
    Recibe un array NumPy de una imagen, detecta el rostro usando MTCNN 
    y extrae el embedding (128D) usando Facenet.
    """
    try:
        # DeepFace acepta arrays NumPy (formato BGR de OpenCV) directamente
        resultados = DeepFace.represent(
            img_path=img_array,
            model_name="Facenet",
            detector_backend="mtcnn",
            enforce_detection=True
        )
        
        # Validar para verificación 1:1 estricta
        if len(resultados) > 1:
            return None, f"Se detectaron {len(resultados)} rostros. La verificación requiere exactamente 1."
            
        return resultados[0]["embedding"], "OK"
        
    except ValueError:
        return None, "No se detectó ningún rostro en la imagen."
    except Exception as e:
        return None, f"Error en el procesamiento: {str(e)}"

def calculate_cosine_distance(emb1, emb2):
    """
    Calcula la Distancia Coseno entre dos embeddings. 
    Para Facenet, el umbral estándar de aceptación es 0.40.
    """
    a = np.array(emb1)
    b = np.array(emb2)
    # Fórmula matemática de similitud y distancia coseno
    similitud = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    distancia = 1.0 - similitud
    return float(distancia)