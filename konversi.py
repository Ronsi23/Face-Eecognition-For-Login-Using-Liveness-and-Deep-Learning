import os
import cv2

# Path dataset kamu
dataset_path = 'dataset_split'

# Loop semua folder dalam dataset
for folder_name in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder_name)

    # Pastikan folder
    if os.path.isdir(folder_path):
        print(f'Processing folder: {folder_name}')

        # Loop semua gambar dalam folder
        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)

            # Baca gambar (grayscale atau color)
            img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)

            # Skip kalau gambar tidak bisa dibaca
            if img is None:
                print(f'Skip: {img_path} (file rusak atau bukan gambar)')
                continue

            # Jika grayscale (1 channel)
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

            # Jika 4 channel (ada alpha), buang alpha
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

            # Save ulang gambar
            cv2.imwrite(img_path, img)

print("Konversi selesai! Semua gambar sekarang 3 channel (RGB).")
