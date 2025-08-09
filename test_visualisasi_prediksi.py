import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report

# Load Model
model = load_model('face_recognition6_vgg16.h5')

# Parameter
image_size = (224, 224)
batch_size = 32

# Data Test
test_datagen = ImageDataGenerator(rescale=1./255)

test_gen = test_datagen.flow_from_directory(
    'split/test',
    target_size=image_size,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

# Prediksi
Y_pred = model.predict(test_gen)
y_pred = np.argmax(Y_pred, axis=1)
y_true = test_gen.classes
labels = list(test_gen.class_indices.keys())

print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=labels))

# Visualisasi Benar & Salah
import random

plt.figure(figsize=(15,10))

for i in range(25):  # tampilkan 15 gambar random
    idx = random.randint(0, len(y_pred)-1)
    img_path = test_gen.filepaths[idx]
    img = plt.imread(img_path)
    
    true_label = labels[y_true[idx]]
    pred_label = labels[y_pred[idx]]

    plt.subplot(5, 5, i+1)
    plt.imshow(img)
    color = 'green' if y_true[idx] == y_pred[idx] else 'red'
    plt.title(f"T:{true_label}\nP:{pred_label}", color=color)
    plt.axis('off')

plt.tight_layout()
plt.savefig('visualisasi_prediksi.png')
plt.show()
