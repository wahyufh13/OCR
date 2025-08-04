import cv2
import numpy as np
from ultralytics import YOLO
from util import read_license_plate

# ==============================
# 1. Inisialisasi
# ==============================
license_plate_detector = YOLO(
    r'C:\Users\adity\Downloads\automatic-number-plate-recognition-python-yolov8-main\runs\train\first\weights\best.pt'
)

# Gunakan webcam (0 untuk internal, 1 untuk eksternal)
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 2. Deteksi Plat Nomor
    license_plates = license_plate_detector(frame)[0]

    for license_plate in license_plates.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = license_plate

        # Tambahkan padding untuk OCR
        pad = 8
        x1p = max(int(x1) - pad, 0)
        y1p = max(int(y1) - pad, 0)
        x2p = min(int(x2) + pad, frame.shape[1])
        y2p = min(int(y2) + pad, frame.shape[0])

        # Crop plat nomor
        license_plate_crop = frame[y1p:y2p, x1p:x2p]

        # OCR dengan PaddleOCR
        license_plate_text, license_plate_text_score = read_license_plate(license_plate_crop)

        # Visualisasi
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        if license_plate_text is not None:
            display_text = f"{license_plate_text} ({license_plate_text_score:.2f})"
            cv2.putText(frame, display_text, (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Tampilkan hasil
    cv2.imshow("License Plate OCR - PaddleOCR", frame)

    # Tekan 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Program selesai!")
