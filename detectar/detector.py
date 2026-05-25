from ultralytics import YOLO
import cv2
import os

# ==========================
# CARGAR MODELO
# ==========================
model = YOLO("yolov8x.pt")  # modelo 50% exitoso yolov8n.pt rápido pero menos preciso /// yolov8x → mucho más preciso

# ==========================
# CARPETA DE ENTRADA
# ==========================
carpeta = "fotos"

# Crear carpeta resultados
os.makedirs("resultados", exist_ok=True)

# ==========================
# RECORRER TODAS LAS FOTOS
# ==========================
for archivo in os.listdir(carpeta):

    if archivo.endswith((".jpg", ".jpeg", ".png")):

        ruta_imagen = os.path.join(carpeta, archivo)

        img = cv2.imread(ruta_imagen)

        results = model(
            img,
            imgsz=1920,
            conf=0.12
        )

        personas = 0
        palomas = 0

        for r in results:

            for box in r.boxes:

                clase = int(box.cls[0])
                nombre = model.names[clase]

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # PERSONAS → VERDE
                if nombre == "person":

                    personas += 1

                    cv2.rectangle(
                        img,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        img,
                        "Persona",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2
                    )

                # PALOMAS → AZUL
                elif nombre == "bird":

                    palomas += 1

                    cv2.rectangle(
                        img,
                        (x1, y1),
                        (x2, y2),
                        (255, 0, 0),
                        2
                    )

                    cv2.putText(
                        img,
                        "Paloma",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 0, 0),
                        2
                    )

        # CONTADORES
        cv2.putText(
            img,
            f"Personas: {personas}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            3
        )

        cv2.putText(
            img,
            f"Palomas: {palomas}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            3
        )

        # GUARDAR RESULTADO
        salida = os.path.join("resultados", archivo)
        cv2.imwrite(salida, img)

        print(f"{archivo}")
        print(f"   Personas: {personas}")
        print(f"   Palomas: {palomas}")
        print("-" * 40)

print("Proceso terminado.")