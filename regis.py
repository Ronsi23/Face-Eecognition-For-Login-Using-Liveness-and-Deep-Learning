import cv2
import os
from mtcnn import MTCNN
from PIL import Image
import numpy as np

# Inisialisasi MTCNN
detector = MTCNN()

# Input nama user
nama = input("Masukkan nama: ")

# Membuat folder dataset
folder_path = f"dataset/{nama}"
os.makedirs(folder_path, exist_ok=True)

# Aktifkan webcam
cap = cv2.VideoCapture(0)

print("Mengambil wajah... Target: 500 wajah")

count = 0
max_wajah = 500

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hasil_deteksi = detector.detect_faces(frame_rgb)

    for face in hasil_deteksi:
        x, y, width, height = face['box']
        x, y = abs(x), abs(y)
        face_crop = frame_rgb[y:y+height, x:x+width]

        # Resize dan greyscale
        face_pil = Image.fromarray(face_crop).convert('L')
        face_resized = face_pil.resize((160, 160))

        # Simpan wajah
        file_path = f"{folder_path}/{nama}_{count}.jpg"
        face_resized.save(file_path)
        count += 1

        # Kotak deteksi
        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)

        # Jika sudah 500 wajah, stop
        if count >= max_wajah:
            print("Pengambilan 500 wajah selesai.")
            cap.release()
            cv2.destroyAllWindows()
            print(f"Data wajah disimpan di: {folder_path}")
            exit()

    cv2.imshow("Registrasi Wajah", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print(f"Total wajah tersimpan: {count}")
print(f"Data wajah disimpan di: {folder_path}")
