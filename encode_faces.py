import face_recognition
import pickle
import os
import cv2

print("[INFO] Iniciando el procesamiento de caras...")
# Ruta a la carpeta del dataset
dataset_path = "dataset"

# Listas para guardar las "huellas" (encodings) y los nombres
known_encodings = []
known_names = []

# Iteramos sobre cada persona en el dataset
for person_name in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person_name)

    # Nos aseguramos de que sea una carpeta
    if not os.path.isdir(person_path):
        continue

    print(f"[+] Procesando a: {person_name}")

    # Iteramos sobre cada imagen de la persona
    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)

        try:
            # Cargamos la imagen
            # Usamos cv2.imread y convertimos de BGR (OpenCV) a RGB (face_recognition)
            image_bgr = cv2.imread(image_path)
            if image_bgr is None:
                print(f"[WARN] No se pudo cargar la imagen {image_path}, saltando...")
                continue

            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

            # Detectamos las caras en la imagen (usando 'hog')
            boxes = face_recognition.face_locations(image_rgb, model="hog")

            # Obtenemos los encodings (las "huellas")
            encodings = face_recognition.face_encodings(image_rgb, boxes)

            # Guardamos el primer encoding encontrado
            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(person_name)
            else:
                print(f"[WARN] No se encontraron caras en {image_path}, saltando...")

        except Exception as e:
            print(f"[ERROR] Error procesando {image_path}: {e}")

# Guardamos los encodings y los nombres en un archivo pickle
print("[INFO] Guardando encodings...")
data = {"encodings": known_encodings, "names": known_names}

# Usamos 'wb' (write binary) para escribir el archivo
with open("encodings.pickle", "wb") as f:
    f.write(pickle.dumps(data))

print("[INFO] Encodings guardados exitosamente en 'encodings.pickle'")