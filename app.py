import cv2
import numpy as np
import easyocr
from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
from plate_rec import process_image_plate  # Импортируем нашу функцию

app = FastAPI(title="KZ Plate Recognition API")

print("Загрузка тяжелых ML моделей в память сервера...")
yolo_model = YOLO("models/best.pt")
ocr_reader = easyocr.Reader(['en'], gpu=False)
print("Сервер готов к обработке запросов.")

@app.post("/predict")
async def predict_plate(file: UploadFile = File(...)):
    # 1. Читаем бинарные данные загруженного файла
    file_bytes = await file.read()
    
    # 2. Декодируем байты в формат изображения OpenCV (Numpy array)
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return {"status": "error", "message": "Invalid image file"}

    # 3. Передаем картинку и синглтоны моделей в функцию обработки
    plates = process_image_plate(img, yolo_model, ocr_reader)
    
    # 4. Возвращаем валидный JSON
    return {
        "status": "success",
        "found_count": len(plates),
        "detected_plates": plates
    }