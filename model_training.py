"""
import matplotlib.pyplot as plt
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Flatten, Dense, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint

# Tentukan path dataset
train_dir = "split/train"  # Path ke dataset training
valid_dir = "split/valid"  # Path ke dataset validasi

# Image augmentation untuk training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    brightness_range=(0.7, 1.3),
    rotation_range=40,
    width_shift_range=0.25,
    height_shift_range=0.25,
    fill_mode='nearest',
    channel_shift_range=30.0,
    shear_range=0.3,
    zoom_range=0.4,
    horizontal_flip=True,
)

# Hanya rescale untuk validasi
valid_datagen = ImageDataGenerator(rescale=1. / 255)

# Load dataset training
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),  # Ukuran sesuai arsitektur VGG16
    color_mode='rgb',
    class_mode='binary',  # Binary classification
    batch_size=32,
    shuffle=True
)

# Load dataset validasi
valid_generator = valid_datagen.flow_from_directory(
    valid_dir,
    target_size=(224, 224),
    color_mode='rgb',
    class_mode='binary',
    batch_size=32
)

# Load pre-trained VGG16 tanpa top (fully connected layers)
base_model = VGG16(
    weights="imagenet",  # Gunakan bobot pre-trained ImageNet
    include_top=False,  # Tidak menggunakan fully connected layer bawaan
    input_tensor=Input(shape=(224, 224, 3))  # Input tensor
)

# Membekukan semua layer pre-trained
base_model.trainable = False

# Tambahkan custom fully connected layers
x = Flatten()(base_model.output)
x = Dense(512, activation='relu')(x)
x = Dropout(0.5)(x)
x = Dense(1, activation='sigmoid')(x)  # Binary classification

# Buat model
model = Model(inputs=base_model.input, outputs=x)
model.summary()

# Kompilasi model
model.compile(
    loss='binary_crossentropy',
    optimizer=Adam(learning_rate=0.0001),
    metrics=['accuracy']
)

# Callback untuk menyimpan model terbaik
checkpoint = ModelCheckpoint(
    filepath='face_recognition2.h5',
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# Training model dan simpan history
history = model.fit(
    train_generator,
    validation_data=valid_generator,
    epochs=50,
    callbacks=[checkpoint]
)

# Plot grafik akurasi dan loss
# Grafik akurasi
plt.figure(figsize=(12, 6))

# Akurasi Training dan Validation
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# Grafik Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# Tampilkan grafik
plt.tight_layout()
plt.savefig('hasil_plot.png')
""" 

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2

# Path Dataset
dataset_path = 'dataset_split2/train'

# Hyperparameter
image_size = (224, 224)
batch_size = 32
epochs = 50
lr = 0.0001
reg = 0.001  # Regularisasi L2

# Data Augmentation
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    dataset_path,
    target_size=image_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    dataset_path,
    target_size=image_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

# Load VGG16 tanpa top
base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224,224,3))

# Freeze VGG16
for layer in base_model.layers:
    layer.trainable = False

# Custom Head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu', kernel_regularizer=l2(reg))(x)
x = Dropout(0.5)(x)
x = Dense(256, activation='relu', kernel_regularizer=l2(reg))(x)
x = Dropout(0.5)(x)

output = Dense(train_gen.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

# Compile
model.compile(optimizer=Adam(lr), loss='categorical_crossentropy', metrics=['accuracy'])

# Summary
model.summary()

# EarlyStopping
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Training
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs,
    callbacks=[early_stop]
)

# Save Model
model.save('face_recognition2_vgg16.h5')
print('Model saved as face_recognition2_vgg16.h5')

# Plot Akurasi & Loss
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend()
plt.title('Accuracy')

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.title('Loss')

plt.savefig('hasil_plot3.png')
