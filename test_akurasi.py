import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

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

# Evaluasi
loss, acc = model.evaluate(test_gen)
print(f"Test Loss: {loss}")
print(f"Test Accuracy: {acc}")
