import cv2
import face_recognition
import pickle
import numpy as np
import mediapipe as mp  # Importamos MediaPipe
import datetime
import time

# --- Funciones visuales adicionales ---

FONT = cv2.FONT_HERSHEY_SIMPLEX

def dibujar_barra_superior(frame, fps):
    # Dibuja una barra en la parte superior con el título, la hora y los FPS
    h, w, _ = frame.shape
    cv2.rectangle(frame, (0, 0), (w, 40), (30, 30, 30), cv2.FILLED)

    titulo = "FrontDesk - Reconocimiento Facial"
    cv2.putText(frame, titulo, (10, 27), FONT, 0.7, (255, 255, 255), 2)

    hora_actual = datetime.datetime.now().strftime("%H:%M:%S")
    texto_derecha = f"{hora_actual}  |  ACTIVO  |  FPS: {fps:.1f}"
    (tw, th), _ = cv2.getTextSize(texto_derecha, FONT, 0.6, 2)
    cv2.putText(frame, texto_derecha, (w - tw - 10, 27), FONT, 0.6, (200, 200, 200), 2)

def dibujar_panel_inferior(frame, mensaje_principal, instruccion='Presiona "q" para salir'):
    # Dibuja un panel semitransparente abajo con el mensaje de estado
    overlay = frame.copy()
    h, w, _ = frame.shape
    panel_height = 60

    cv2.rectangle(overlay, (0, h - panel_height), (w, h), (0, 0, 0), cv2.FILLED)

    alpha = 0.5
    frame[:] = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    # Mensaje principal a la izquierda
    cv2.putText(frame, mensaje_principal, (10, h - 25), FONT, 0.7, (255, 255, 255), 2)

    # Instrucción a la derecha
    (tw, th), _ = cv2.getTextSize(instruccion, FONT, 0.6, 2)
    cv2.putText(frame, instruccion, (w - tw - 10, h - 20), FONT, 0.6, (220, 220, 220), 2)

def dibujar_etiqueta(frame, texto, left, top, color):
    # Dibuja una etiqueta rellena encima del rostro
    (text_w, text_h), baseline = cv2.getTextSize(texto, FONT, 0.6, 2)
    cv2.rectangle(frame, (left, top - text_h - 10), (left + text_w + 10, top), color, cv2.FILLED)
    cv2.putText(frame, texto, (left + 5, top - 5), FONT, 0.6, (0, 0, 0), 2)

print("[INFO] Cargando encodings...")
# Cargamos el archivo de encodings que generamos
data = pickle.loads(open("encodings.pickle", "rb").read())
known_encodings = data["encodings"]
known_names = data["names"]

# --- Inicialización de MediaPipe Face Detection ---
mp_face_detection = mp.solutions.face_detection
# model_selection=1 para "full-range" (detecta hasta 5 metros)
# min_detection_confidence=0.5 para filtrar detecciones débiles
face_detector = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

print("[INFO] Iniciando la cámara...")
# Iniciamos la captura de video (0 es la cámara web por defecto)
video_capture = cv2.VideoCapture(0)

# Variable para calcular FPS
tiempo_anterior = time.time()

while True:
    # 1. Capturamos un solo frame de video
    ret, frame = video_capture.read()
    if not ret:
        print("[ERROR] No se pudo leer el frame. Saliendo...")
        break

    # 2. Convertimos el frame de BGR (OpenCV) a RGB (MediaPipe)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Obtenemos las dimensiones del frame
    h, w, _ = frame.shape

    # --- 3. Detección de Caras con MediaPipe ---
    results = face_detector.process(rgb_frame)

    # Lista para guardar los boxes en formato (top, right, bottom, left)
    face_locations_pixel = []

    if results.detections:
        for detection in results.detections:
            # Extraemos el bounding box normalizado
            bbox_norm = detection.location_data.relative_bounding_box

            # Convertimos a coordenadas en píxeles
            left = int(bbox_norm.xmin * w)
            top = int(bbox_norm.ymin * h)
            width = int(bbox_norm.width * w)
            height = int(bbox_norm.height * h)

            right = left + width
            bottom = top + height

            # Aseguramos que las coordenadas estén dentro de la imagen
            top = max(0, top)
            left = max(0, left)
            bottom = min(h, bottom)
            right = min(w, right)

            # Agregamos el box a nuestra lista
            face_locations_pixel.append((top, right, bottom, left))

    # --- 4. Codificación y Comparación (face_recognition) ---
    # Usamos los boxes de MediaPipe para obtener los encodings
    current_face_encodings = face_recognition.face_encodings(rgb_frame, face_locations_pixel)

    face_names = []

    # Iteramos sobre los encodings encontrados en el frame
    for face_encoding in current_face_encodings:

        # Comparamos con nuestros encodings conocidos
        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)
        name = "Desconocido"

        # Encontramos la mejor coincidencia
        face_distances = face_recognition.face_distance(known_encodings, face_encoding)
        best_match_index = np.argmin(face_distances)

        if matches[best_match_index]:
            name = known_names[best_match_index]

        face_names.append(name)

    # --- 5. Dibujar Resultados en el frame (OpenCV) ---
    for (top, right, bottom, left), name in zip(face_locations_pixel, face_names):

        # Color verde para conocidos, rojo para desconocidos
        color = (0, 255, 0)
        if name == "Desconocido":
            color = (0, 0, 255)

            # Dibujar el rectángulo
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        # Dibujar la etiqueta con el nombre (mejorada visualmente)
        # Reemplazamos solo la parte visual, sin cambiar la lógica
        # cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
        # font = cv2.FONT_HERSHEY_DUPLEX
        # cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)
        dibujar_etiqueta(frame, name, left, top, color)

    # --- 5.1 Calculamos FPS y mensaje de estado para el panel inferior ---
    tiempo_actual = time.time()
    delta = tiempo_actual - tiempo_anterior
    fps = 1.0 / delta if delta > 0 else 0.0
    tiempo_anterior = tiempo_actual

    if len(face_names) == 0:
        mensaje_estado = "No se detectan rostros."
    elif all(n == "Desconocido" for n in face_names):
        mensaje_estado = "Rostro(s) no reconocido(s)."
    else:
        # Tomamos el primer nombre reconocido como mensaje principal
        nombre_principal = next((n for n in face_names if n != "Desconocido"), "Usuario")
        mensaje_estado = f"Bienvenido/a, {nombre_principal}"

    # Dibujamos barra superior y panel inferior
    dibujar_barra_superior(frame, fps)
    dibujar_panel_inferior(frame, mensaje_estado)

    # 6. Mostrar la imagen resultante
    cv2.imshow('Reconocimiento Facial AVANZADO (Presiona "q" para salir)', frame)

    # 7. Salir del bucle con la tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Liberamos la cámara y cerramos todas las ventanas
video_capture.release()
cv2.destroyAllWindows()
print("[INFO] Sistema de reconocimiento apagado.")