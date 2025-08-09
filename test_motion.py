import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import matplotlib.pyplot as plt
from mtcnn import MTCNN

# Load Model
model = load_model('fface_recognition6_vgg16.h5')

# Label Kelas
labels = ['Adel', 'Ady', 'Aulia', 'Budi', 'Cindy', 'Dina', 'Hamid', 'Haycal', 'Hendian', 'Lina', 'Rony', 'Rosa']

# Inisialisasi Detector
detector = MTCNN()

# Setting nama & file gambar
nama = 'Rony'
file_gambar = 'Rony_72.jpg'

# Path gambar
img_path = os.path.join('split', 'test', nama, file_gambar)

# Load gambar
ori = cv2.imread(img_path)
if ori is None:
    print(f"Gambar {img_path} tidak ditemukan!")
    exit()

ori = cv2.cvtColor(ori, cv2.COLOR_BGR2RGB)

# Simulasi kondisi gambar
images = {
    'Original': ori,
    'Blur': cv2.GaussianBlur(ori, (15, 15), 0),
    'Dark': cv2.convertScaleAbs(ori, alpha=0.5, beta=0),
    'Noise': cv2.add(ori, np.random.randint(0, 50, ori.shape, dtype='uint8'))
}

plt.figure(figsize=(12, 8))

for i, (kondisi, img) in enumerate(images.items()):
    hasil = img.copy()
    faces = detector.detect_faces(hasil)

    for face in faces:
        x, y, w, h = face['box']
        x, y = abs(x), abs(y)
        face_crop = hasil[y:y+h, x:x+w]
        face_resized = cv2.resize(face_crop, (224, 224))
        face_resized = face_resized.astype('float32') / 255.0
        face_resized = img_to_array(face_resized)
        face_resized = np.expand_dims(face_resized, axis=0)

        pred = model.predict(face_resized)
        class_index = np.argmax(pred)
        class_name = labels[class_index]
        confidence = pred[0][class_index] * 100

        cv2.rectangle(hasil, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(hasil, f'{class_name} ({confidence:.2f}%)', (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    plt.subplot(2, 2, i+1)
    plt.imshow(hasil)
    plt.title(kondisi)
    plt.axis('off')

plt.tight_layout()
plt.savefig('robustness_test.png')

