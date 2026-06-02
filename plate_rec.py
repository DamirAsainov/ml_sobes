import cv2
import re
from ultralytics import YOLO
import easyocr

KZ_PLATE_PATTERN = re.compile(r'[0-9]{2,3}[A-Z]{2,3}[0-9]{2}')

def process_image_plate(img, model, reader):
    yolo_results = model(img, verbose=False)
    boxes = yolo_results[0].boxes.xyxy.cpu().numpy()
    
    if len(boxes) == 0:
        return []

    detected_plates = []

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box[:4])
        
        box_height = y2 - y1
        y2_cropped = int(y2 - box_height * 0.2) 
        
        h, w, _ = img.shape
        crop_img = img[max(0, y1):min(h, y2_cropped), max(0, x1):min(w, x2)]
        
        # OCR
        ocr_results = reader.readtext(crop_img, detail=0)
        if not ocr_results:
            continue
            
        raw_text = "".join(ocr_results).upper()
        clean_text = re.sub(r'[^A-Z0-9]', '', raw_text)
        
        match = KZ_PLATE_PATTERN.search(clean_text)
        if match:
            detected_plates.append(match.group(0))
            
    return detected_plates

if __name__ == "__main__":
   
    
    print("Локальный запуск скрипта...")
    yolo_model = YOLO("models/best.pt")
    ocr_reader = easyocr.Reader(['en'], gpu=False)
    
    test_img = cv2.imread("test2.jpg")
    if test_img is not None:
        plates = process_image_plate(test_img, yolo_model, ocr_reader)
        print(f"Результат локального теста: {plates}")
    else:
        print("Не удалось загрузить test2.jpg")