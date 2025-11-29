from flask import Flask, render_template, Response
import cv2
import face_recognition
import pickle
import numpy as np
import mediapipe as mp
import datetime
import time
import os
import warnings

# Suprimir warnings molestos
warnings.filterwarnings('ignore', category=UserWarning)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['GLOG_minloglevel'] = '2'

app = Flask(__name__)

# --- FUNCIONES VISUALES ADICIONALES ---
FONT = cv2.FONT_HERSHEY_SIMPLEX


def dibujar_barra_superior(frame, fps):
    h, w, _ = frame.shape
    cv2.rectangle(frame, (0, 0), (w, 40), (30, 30, 30), cv2.FILLED)

    titulo = "Reconocimiento Facial"
    cv2.putText(frame, titulo, (10, 27), FONT, 0.7, (255, 255, 255), 2)

    hora_actual = datetime.datetime.now().strftime("%H:%M:%S")
    texto_derecha = f"{hora_actual}  |  ACTIVO  |  FPS: {fps:.1f}"
    (tw, th), _ = cv2.getTextSize(texto_derecha, FONT, 0.6, 2)
    cv2.putText(frame, texto_derecha, (w - tw - 10, 27), FONT, 0.6, (200, 200, 200), 2)


def dibujar_panel_inferior(frame, mensaje_principal, instruccion='Sistema Web Activo'):
    overlay = frame.copy()
    h, w, _ = frame.shape
    panel_height = 60

    cv2.rectangle(overlay, (0, h - panel_height), (w, h), (0, 0, 0), cv2.FILLED)

    alpha = 0.5
    frame[:] = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    cv2.putText(frame, mensaje_principal, (10, h - 25), FONT, 0.7, (255, 255, 255), 2)

    (tw, th), _ = cv2.getTextSize(instruccion, FONT, 0.6, 2)
    cv2.putText(frame, instruccion, (w - tw - 10, h - 20), FONT, 0.6, (220, 220, 220), 2)


def dibujar_etiqueta(frame, texto, left, top, color):
    (text_w, text_h), baseline = cv2.getTextSize(texto, FONT, 0.6, 2)
    cv2.rectangle(frame, (left, top - text_h - 10), (left + text_w + 10, top), color, cv2.FILLED)
    cv2.putText(frame, texto, (left + 5, top - 5), FONT, 0.6, (0, 0, 0), 2)


# --- CARGA DE RECURSOS ---
print("[INFO] Cargando encodings y modelos...")
with open("encodings.pickle", "rb") as f:
    data = pickle.load(f)
known_encodings = data["encodings"]
known_names = data["names"]

mp_face_detection = mp.solutions.face_detection
face_detector = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)


# --- FUNCIÓN GENERADORA OPTIMIZADA PARA WEB ---
def generate_frames():
    video_capture = cv2.VideoCapture(0)

    # OPTIMIZACIÓN 1: Configurar cámara
    video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    video_capture.set(cv2.CAP_PROP_FPS, 30)
    video_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    tiempo_anterior = time.time()

    # OPTIMIZACIÓN 2: Procesamiento selectivo
    frame_count = 0
    process_every_n_frames = 3  # Procesa 1 de cada 3 frames (MÁS RÁPIDO)

    # Cache de resultados
    cached_face_locations = []
    cached_face_names = []

    # OPTIMIZACIÓN 3: Reducir tamaño de procesamiento
    scale_factor = 0.4  # 40% del tamaño original (MÁS RÁPIDO)

    try:
        while True:
            success, frame = video_capture.read()
            if not success:
                break

            frame_count += 1
            h, w = frame.shape[:2]

            # SOLO procesamos cada N frames
            if frame_count % process_every_n_frames == 0:
                # Reducir frame para procesamiento
                small_frame = cv2.resize(frame, (0, 0), fx=scale_factor, fy=scale_factor)
                rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                small_h, small_w = small_frame.shape[:2]

                results = face_detector.process(rgb_frame)

                face_locations_pixel = []

                if results.detections:
                    for detection in results.detections:
                        bbox = detection.location_data.relative_bounding_box

                        # Coordenadas en el frame pequeño
                        left = int(bbox.xmin * small_w)
                        top = int(bbox.ymin * small_h)
                        width = int(bbox.width * small_w)
                        height = int(bbox.height * small_h)

                        # Escalar de vuelta al tamaño original
                        left = int(left / scale_factor)
                        top = int(top / scale_factor)
                        width = int(width / scale_factor)
                        height = int(height / scale_factor)

                        top, left = max(0, top), max(0, left)
                        bottom, right = min(h, top + height), min(w, left + width)
                        face_locations_pixel.append((top, right, bottom, left))

                # Reconocimiento
                current_face_encodings = face_recognition.face_encodings(rgb_frame,
                                                                         [(int(t * scale_factor), int(r * scale_factor),
                                                                           int(b * scale_factor), int(l * scale_factor))
                                                                          for (t, r, b, l) in face_locations_pixel])

                face_names = []

                for face_encoding in current_face_encodings:
                    TOLERANCE = 0.45
                    face_distances = face_recognition.face_distance(known_encodings, face_encoding)
                    best_match_index = np.argmin(face_distances)
                    best_distance = face_distances[best_match_index]

                    if best_distance < TOLERANCE:
                        name = f"SOSPECHOSO_{known_names[best_match_index]}"
                    else:
                        name = "NO_SOSPECHOSO"

                    face_names.append(name)

                # Guardamos en cache
                cached_face_locations = face_locations_pixel
                cached_face_names = face_names

            # SIEMPRE dibujamos (usando datos cacheados)
            for (top, right, bottom, left), name in zip(cached_face_locations, cached_face_names):
                if name.startswith("SOSPECHOSO_"):
                    color = (0, 0, 255)  # ROJO
                else:
                    color = (0, 255, 0)  # VERDE

                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                dibujar_etiqueta(frame, name, left, top, color)

            # Calcular FPS y mensaje de estado
            tiempo_actual = time.time()
            delta = tiempo_actual - tiempo_anterior
            fps = 1.0 / delta if delta > 0 else 0.0
            tiempo_anterior = tiempo_actual

            if len(cached_face_names) == 0:
                mensaje_estado = "No se detectan rostros."
            elif all(n == "NO_SOSPECHOSO" for n in cached_face_names):
                mensaje_estado = "Personas no identificadas en el sistema."
            else:
                sospechosos = [n.replace("SOSPECHOSO_", "") for n in cached_face_names if n.startswith("SOSPECHOSO_")]
                if sospechosos:
                    nombre_principal = sospechosos[0]
                    mensaje_estado = f"¡ALERTA! Sospechoso detectado: {nombre_principal}"
                else:
                    mensaje_estado = "Monitoreando..."

            # Dibujar barras y paneles
            dibujar_barra_superior(frame, fps)
            dibujar_panel_inferior(frame, mensaje_estado)

            # OPTIMIZACIÓN 4: Reducir resolución para transmisión web
            frame_web = cv2.resize(frame, (640, 480))

            # OPTIMIZACIÓN 5: Comprimir agresivamente para web
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 70]  # 70% calidad (balance)
            ret, buffer = cv2.imencode('.jpg', frame_web, encode_param)
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        video_capture.release()


# --- RUTAS ---
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame',
                    headers={'Cache-Control': 'no-cache, no-store, must-revalidate',
                             'Pragma': 'no-cache',
                             'Expires': '0'})


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=80, debug=False, threaded=True)