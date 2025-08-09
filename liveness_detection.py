import cv2
import numpy as np
import os
from keras.models import load_model
from mtcnn import MTCNN
from keras.applications.vgg16 import preprocess_input
from keras.preprocessing.image import img_to_array
from liveness_module import detect_liveness

# Path ke folder dataset (untuk mengambil nama-nama class)
dataset_path = 'dataset_split2/test'

# Load model face recognition
model = load_model('face_recognition_vgg16.h5')

# Auto-load nama-nama class dari folder dataset
class_names = sorted(os.listdir(dataset_path))
print(f'Class Names: {class_names}')

# Inisialisasi detektor wajah MTCNN
detector = MTCNN()

# Buka webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = detector.detect_faces(frame)

    for face in faces:
        x, y, w, h = face['box']

        # Pastikan bounding box dalam batas frame
        x, y = max(0, x), max(0, y)
        w, h = abs(w), abs(h)

        # Crop wajah dari frame
        face_crop_liveness = frame[y:y+h, x:x+w]

        # Validasi ukuran wajah (hindari error jika crop terlalu kecil)
        if face_crop_liveness.size == 0 or face_crop_liveness.shape[0] < 60 or face_crop_liveness.shape[1] < 60:
            continue  # skip wajah ini

        # Deteksi liveness (spoof vs real)
        is_live = detect_liveness(face_crop_liveness)

        if is_live:
            # Preprocessing untuk face recognition
            face_crop = cv2.resize(face_crop_liveness, (224, 224))
            face_crop = img_to_array(face_crop)
            face_crop = np.expand_dims(face_crop, axis=0)
            face_crop = preprocess_input(face_crop)

            # Prediksi wajah
            pred = model.predict(face_crop)
            class_index = np.argmax(pred)
            confidence = np.max(pred)

            label = f'{class_names[class_index]} ({confidence*100:.2f}%)'
            box_color = (0, 255, 0)  # Hijau untuk wajah asli
        else:
            label = "Spoof detected"
            box_color = (0, 0, 255)  # Merah untuk spoof

        # Gambar bounding box dan label
        cv2.rectangle(frame, (x, y), (x+w, y+h), box_color, 2)
        (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x, y), (x + label_width, y + label_height + 10), box_color, -1)
        cv2.putText(frame, label, (x, y + label_height), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    # Tampilkan hasil deteksi di window
    cv2.imshow('Realtime Face Recognition with Liveness Detection', frame)

    # Tekan 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()