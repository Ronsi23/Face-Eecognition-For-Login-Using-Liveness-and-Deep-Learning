import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from mtcnn import MTCNN

# Load Model
model = load_model('face_recognition2_vgg16.h5')

# Label Kelas
labels = ['Adel', 'Ady', 'Aulia', 'Budi', 'Cindy', 'Dina', 'Hamid', 'Haycal', 'Hendian', 'Lina', 'Rony', 'Rosa']  # Ganti sesuai class_indices saat training

# Inisialisasi Detector
detector = MTCNN()

# Webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hasil = frame.copy()
    faces = detector.detect_faces(frame)

    for face in faces:
        x, y, w, h = face['box']
        x, y = abs(x), abs(y)
        face_crop = frame[y:y+h, x:x+w]

        try:
            face_resized = cv2.resize(face_crop, (224, 224))
            face_resized = face_resized.astype('float32') / 255.0
            face_resized = img_to_array(face_resized)
            face_resized = np.expand_dims(face_resized, axis=0)

            pred = model.predict(face_resized)
            class_index = np.argmax(pred)
            class_name = labels[class_index]
            confidence = pred[0][class_index] * 100

            color = (0,255,0) if confidence > 70 else (0,0,255)

            cv2.rectangle(hasil, (x, y), (x+w, y+h), color, 2)
            cv2.putText(hasil, f'{class_name} ({confidence:.2f}%)', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        except:
            continue

    cv2.imshow('Face Recognition Realtime', hasil)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
