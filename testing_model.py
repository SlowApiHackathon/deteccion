
import cv2
from ultralytics import YOLO
from fastapi import FastAPI, File, UploadFile
import os
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from PIL import Image
import io

# Cargar el modelo entrenado
model = YOLO("/home/napo/potholes_detection/runs/detect/pothole_detector3/weights/best.pt")



app = FastAPI()

os.makedirs("processed_images", exist_ok=True)


@app.post("/detect_potholes/")
async def detect_potholes(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    image_path = f"processed_images/{file.filename}"
    image.save(image_path)

    # Realizar la predicción
    results = model.predict(source=image_path, show=False, save=False)

    response = {
        "bache_detectado": False,
        "confianza": 0,
        "severidad": None,
        "imagen_resultado": None
    }

    if len(results[0].boxes) > 0:
        box = results[0].boxes.xyxy[0]
        conf = float(results[0].boxes.conf[0])
        x1, y1, x2, y2 = box
        width, height = x2 - x1, y2 - y1
        area = width * height

        img_h, img_w = results[0].orig_shape[:2]
        area_ratio = float(area / (img_w * img_h))

        severity_score = area_ratio * conf

        if severity_score < 0.02:
            severity = "leve"
        elif severity_score < 0.05:
            severity = "moderado"
        elif severity_score < 0.1:
            severity = "grave"
        else:
            severity = "crítico"


        if conf >= 0.5:
            response.update({
                "bache_detectado": True,
                "confianza": conf,
                "severidad": severity
            })

        # Dibujar el bounding box sobre la imagen original
        result_img = results[0].plot()  # esto devuelve un ndarray
        result_image_path = f"processed_images/result_{file.filename}"
        cv2.imwrite(result_image_path, result_img)
        response["imagen_resultado"] = result_image_path

    return JSONResponse(content=response)



