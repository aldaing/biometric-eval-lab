import streamlit as st
import numpy as np
import cv2
import time
import sys
import os

# Configurar rutas para importar el motor
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from app.face_engine.recognizer import get_face_data, calculate_cosine_distance

st.set_page_config(page_title="Laboratorio Biométrico", layout="wide")

# ==========================================
# ESTILOS CSS PERSONALIZADOS
# ==========================================
st.markdown("""
<style>
    .porcentaje-alto { font-size: 3.5rem; font-weight: 800; color: #1e293b; text-align: center; margin-bottom: -10px; }
    .badge-alto { background-color: #d1fae5; color: #065f46; padding: 5px 15px; border-radius: 20px; font-weight: 600; font-size: 0.9rem; }
    .badge-bajo { background-color: #fee2e2; color: #991b1b; padding: 5px 15px; border-radius: 20px; font-weight: 600; font-size: 0.9rem; }
    .texto-veredicto { font-size: 1.2rem; font-weight: 600; text-align: center; color: #334155; margin-top: 10px; }
    .fiabilidad-box { background-color: #f0fdf4; border: 1px solid #bbf7d0; color: #166534; padding: 10px; border-radius: 8px; font-size: 0.9rem; margin-top: 15px; }
</style>
""", unsafe_allow_html=True)

st.title("🔬 Laboratorio de Análisis Biométrico")
st.markdown("Plataforma de enrolamiento y verificación para análisis de suplantación de identidad (Spoofing).")

st.sidebar.header("Parámetros del Motor")
umbral = st.sidebar.slider("Umbral Coseno (Facenet)", 0.10, 1.00, 0.40, 0.01)

def load_image_to_cv2(uploaded_file, max_dim=800):
    """
    Convierte el archivo cargado a formato OpenCV y optimiza su tamaño en RAM
    para acelerar la detección de rostros con MTCNN sin perder precisión.
    """
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    # 🚀 OPTIMIZACIÓN 1: Reducir imágenes gigantes a un tamaño manejable
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        escala = max_dim / float(max(h, w))
        img = cv2.resize(img, (int(w * escala), int(h * escala)), interpolation=cv2.INTER_AREA)
    
    return img

# ==========================================
# SECCIÓN 1: CARGA DE IMÁGENES (Enrolamiento vs Evaluación)
# ==========================================
col_ref, col_test = st.columns(2)

with col_ref:
    st.markdown("### 1. Perfil Legítimo (Entrenamiento)")
    ref_files = st.file_uploader("Sube las fotos base del usuario (ej. 30 fotos)", type=['jpg', 'jpeg', 'png'], accept_multiple_files=True, key="refs")
    if ref_files:
        st.success(f"**{len(ref_files)} fotos cargadas para entrenar el perfil.**")
        # Mostrar hasta 5 miniaturas de ejemplo
        cols = st.columns(min(len(ref_files), 5))
        for i, file in enumerate(ref_files[:5]):
            cols[i].image(file, use_container_width=True)

with col_test:
    st.markdown("### 2. Fotos de Prueba (Evaluación)")
    test_files = st.file_uploader("Sube la(s) foto(s) a evaluar contra el perfil", type=['jpg', 'jpeg', 'png'], accept_multiple_files=True, key="tests")
    if test_files:
        st.info(f"**{len(test_files)} rostros añadidos para evaluación.**")
        cols = st.columns(min(len(test_files), 5))
        for i, file in enumerate(test_files[:5]):
            cols[i].image(file, use_container_width=True)

st.markdown("---")

# ==========================================
# SECCIÓN 2: EJECUCIÓN DEL MOTOR
# ==========================================
if ref_files and test_files:
    if st.button("🔍 Iniciar Análisis Biométrico", type="primary", use_container_width=True):
        
        estado = st.status("Inicializando Laboratorio...", expanded=True)
        with estado:
            # 🚀 OPTIMIZACIÓN 2: Caché del Vector Maestro
            # Generamos un ID único basado en los nombres de las fotos subidas en el panel izquierdo
            id_entrenamiento = "".join(sorted([f.name for f in ref_files]))
            
            # Si el ID cambia (el usuario quitó o puso fotos en la izquierda), reprocesamos. Si es igual, usamos caché.
            if 'entrenamiento_id' not in st.session_state or st.session_state.get('entrenamiento_id') != id_entrenamiento:
                st.write(f"⚪ Paso 1: Extrayendo vectores de {len(ref_files)} imágenes de referencia...")
                
                ref_embeddings = []
                for rf in ref_files:
                    rf_cv2 = load_image_to_cv2(rf)
                    enc, msg = get_face_data(rf_cv2)
                    if msg == "OK":
                        ref_embeddings.append(enc)
                
                if not ref_embeddings:
                    estado.update(label="Error Crítico", state="error", expanded=True)
                    st.error("No se detectó ningún rostro válido en el set de entrenamiento.")
                    st.stop()
                    
                st.write(f"🔵 Paso 2: Creando perfil maestro a partir de {len(ref_embeddings)} rostros válidos...")
                template_ref = np.mean(ref_embeddings, axis=0)
                
                # Guardar en memoria caché para futuras comparativas instantáneas
                st.session_state['entrenamiento_id'] = id_entrenamiento
                st.session_state['vector_maestro'] = template_ref
            else:
                st.write("🟢 Perfil maestro cargado desde la memoria caché instantáneamente.")
                template_ref = st.session_state['vector_maestro']
                time.sleep(0.5) # Pausa estética mínima para la animación
            
            st.write(f"🔵 Paso 3: Evaluando {len(test_files)} imagen(es) de prueba...")
            
            resultados = []
            for idx, test_file in enumerate(test_files):
                img_test_cv2 = load_image_to_cv2(test_file)
                enc_test, msg_test = get_face_data(img_test_cv2)
                
                if msg_test == "OK":
                    dist = calculate_cosine_distance(template_ref, enc_test)
                    resultados.append({"file": test_file, "dist": dist, "error": None})
                else:
                    resultados.append({"file": test_file, "dist": None, "error": msg_test})
                    
            estado.update(label="Análisis completado ✓", state="complete", expanded=False)

        # ==========================================
        # SECCIÓN 3: RESULTADOS Y REPORTES
        # ==========================================
        st.markdown("### Resultados del Reporte")
        
        # Usamos la primera foto de referencia solo para ilustrar la tarjeta comparativa "VS"
        foto_ilustrativa_perfil = ref_files[0]
        
        for res in resultados:
            with st.container(border=True):
                if res["error"]:
                    st.error(f"**{res['file'].name}:** {res['error']}")
                    continue
                
                dist = res["dist"]
                porcentaje = max(0.0, (1.0 - dist) * 100)
                
                if dist <= umbral:
                    badge_class = "badge-alto"
                    etiqueta = "ALTA SIMILITUD (COINCIDENCIA)"
                    texto_desc = "La biometría coincide con el perfil entrenado."
                else:
                    badge_class = "badge-bajo"
                    etiqueta = "BAJA SIMILITUD (RECHAZADO)"
                    texto_desc = "El rostro no pertenece al perfil entrenado."
                
                c1, c2, c3 = st.columns([1, 2, 1])
                
                with c1:
                    st.image(foto_ilustrativa_perfil, caption="Perfil Entrenado (Ejemplo)")
                with c2:
                    st.markdown(f'<p class="porcentaje-alto">{porcentaje:.1f}%</p>', unsafe_allow_html=True)
                    st.markdown(f'<div style="text-align: center;"><span class="{badge_class}">{etiqueta}</span></div>', unsafe_allow_html=True)
                    st.markdown(f'<p class="texto-veredicto">{texto_desc}</p>', unsafe_allow_html=True)
                with c3:
                    st.image(res['file'], caption=res['file'].name)
                    
                st.markdown('<div class="fiabilidad-box">✔ <strong>Fiabilidad de comparación: Alta.</strong> Evaluación realizada contra el vector promedio (Average Embedding) de la plantilla del usuario.</div>', unsafe_allow_html=True)

# ==========================================
        # SECCIÓN 4: INFORME CONSOLIDADO Y EXPORTACIÓN
        # ==========================================
        import pandas as pd
        
        st.markdown("---")
        st.markdown("### 📊 Informe Consolidado de la Prueba")
        
        # Construir la estructura de datos para el informe
        datos_informe = []
        for r in resultados:
            if not r["error"]:
                distancia = r["dist"]
                porcentaje_sim = max(0.0, (1.0 - distancia) * 100)
                veredicto = "COINCIDENCIA" if distancia <= umbral else "RECHAZADO"
                
                datos_informe.append({
                    "Archivo_Prueba": r["file"].name,
                    "Distancia_Coseno": round(distancia, 4),
                    "Porcentaje_Similitud (%)": round(porcentaje_sim, 2),
                    "Veredicto": veredicto
                })
            else:
                datos_informe.append({
                    "Archivo_Prueba": r["file"].name,
                    "Distancia_Coseno": "N/A",
                    "Porcentaje_Similitud (%)": "N/A",
                    "Veredicto": f"ERROR: {r['error']}"
                })
                
        # Crear DataFrame y mostrarlo
        df_informe = pd.DataFrame(datos_informe)
        
        if not df_informe.empty:
            st.dataframe(
                df_informe.style.map(
                    lambda v: 'background-color: #d1fae5; color: #065f46;' if v == 'COINCIDENCIA' else ('background-color: #fee2e2; color: #991b1b;' if v == 'RECHAZADO' else ''),
                    subset=['Veredicto']
                ),
                use_container_width=True
            )
            
            # Botón de descarga CSV
            csv = df_informe.to_csv(index=False).encode('utf-8')
            
            col_blank, col_btn = st.columns([3, 1])
            with col_btn:
                st.download_button(
                    label="📥 Descargar Informe (CSV)",
                    data=csv,
                    file_name="informe_evaluacion_biometrica.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True
                )