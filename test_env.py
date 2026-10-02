import sys
from deepface import DeepFace

def test_environment():
    print(f"Python version: {sys.version}")
    
    # Asegúrate de tener una imagen de prueba aquí
    image_path = "test_images/foto.jpg"
    
    try:
        print("1. Probando detección facial con MTCNN...")
        faces = DeepFace.extract_faces(
            img_path=image_path, 
            detector_backend='mtcnn', 
            enforce_detection=True
        )
        print(f"✅ Se detectaron {len(faces)} rostro(s).")
        
        print("2. Probando generación de embedding...")
        print("Descargando modelo Facenet (solo ocurre una vez)...")
        
        embeddings = DeepFace.represent(
            img_path=image_path, 
            model_name='Facenet', 
            detector_backend='mtcnn', 
            enforce_detection=True
        )
        
        vector = embeddings[0]["embedding"]
        print(f"✅ Embedding generado con éxito. Longitud del vector (Facenet): {len(vector)}")
        print("El entorno con DeepFace está 100% listo para el desarrollo.")
        
    except ValueError as ve:
        print(f"❌ Error (¿No hay rostros en la imagen?): {ve}")
    except FileNotFoundError:
        print(f"❌ Error: No se encontró la imagen '{image_path}'.")
    except Exception as e:
        print(f"❌ Error inesperado: {e}")

if __name__ == "__main__":
    test_environment()