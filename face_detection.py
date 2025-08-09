import cv2
from mtcnn import MTCNN
from keras_facenet import FaceNet
import numpy as np

# Load FaceNet untuk encoding wajah
embedder = FaceNet()

# Inisialisasi detektor wajah MTCNN
detector = MTCNN()

# Buka webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam tidak ditemukan!")
    exit()

print("Tekan 'q' untuk keluar.")

while True:
    # Baca frame dari webcam
    ret, frame = cap.read()
    if not ret:
        print("Gagal membaca frame.")
        break

    # Deteksi wajah pada frame
    faces = detector.detect_faces(frame)

    for face in faces:
        # Ekstrak bounding box
        x, y, width, height = face['box']
        x2, y2 = x + width, y + height

        # Gambar kotak di sekitar wajah
        cv2.rectangle(frame, (x, y), (x2, y2), (0, 255, 0), 2)

        # Ekstrak wajah dan ubah ke FaceNet input
        face_crop = frame[y:y2, x:x2]
        face_crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        face_crop_resized = cv2.resize(face_crop_rgb, (160, 160))  # Input FaceNet 160x160
        face_crop_resized = face_crop_resized / 255.0  # Normalisasi

        # Ekstrak encoding wajah
        encoding = embedder.embeddings([face_crop_resized])  # Mendapatkan encoding wajah

        if encoding is not None:
            print("Face encoding:", encoding[0])  # Menampilkan encoding wajah

    # Tampilkan frame
    cv2.imshow("Face Detection", frame)

    # Keluar jika 'q' ditekan
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Tutup webcam dan jendela
cap.release()
cv2.destroyAllWindows()
