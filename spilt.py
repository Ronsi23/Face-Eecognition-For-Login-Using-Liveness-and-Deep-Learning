"""
import os
import shutil
import random

def split_dataset(input_folder, output_folder, train_ratio=0.7, valid_ratio=0.2, test_ratio=0.1):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Paths for train, valid, and test datasets
    train_folder = os.path.join(output_folder, "train")
    valid_folder = os.path.join(output_folder, "valid")
    test_folder = os.path.join(output_folder, "test")
    
    for folder in [train_folder, valid_folder, test_folder]:
        if not os.path.exists(folder):
            os.makedirs(folder)
    
    for class_name in os.listdir(input_folder):
        class_path = os.path.join(input_folder, class_name)
        
        if os.path.isdir(class_path):
            images = os.listdir(class_path)
            random.shuffle(images)  # Shuffle images randomly
            
            # Calculate split sizes
            total_images = len(images)
            train_size = int(total_images * train_ratio)
            valid_size = int(total_images * valid_ratio)
            
            # Create class subfolders in train, valid, and test folders
            train_class_folder = os.path.join(train_folder, class_name)
            valid_class_folder = os.path.join(valid_folder, class_name)
            test_class_folder = os.path.join(test_folder, class_name)
            
            for subfolder in [train_class_folder, valid_class_folder, test_class_folder]:
                if not os.path.exists(subfolder):
                    os.makedirs(subfolder)
            
            # Move images to respective folders
            for i, image_name in enumerate(images):
                source_path = os.path.join(class_path, image_name)
                if i < train_size:
                    dest_path = os.path.join(train_class_folder, image_name)
                elif i < train_size + valid_size:
                    dest_path = os.path.join(valid_class_folder, image_name)
                else:
                    dest_path = os.path.join(test_class_folder, image_name)
                
                shutil.copy(source_path, dest_path)
                print(f"Copied: {source_path} -> {dest_path}")

# Define input and output paths
input_folder = "dataset_grey"  # Folder hasil konversi menjadi greyscale
output_folder = "dataset_split"  # Folder output untuk train, valid, dan test

# Split dataset
split_dataset(input_folder, output_folder)
""" 
import os
import shutil
import random

source_dir = '/home/svg/Aulia/dataset'
dataset_dir = '/home/svg/Aulia/dataset_split'

# Folder tujuan
splits = ['train', 'test', 'valid']

for split in splits:
    os.makedirs(os.path.join(dataset_dir, split), exist_ok=True)

# Loop semua folder orang
for person in os.listdir(source_dir):
    person_path = os.path.join(source_dir, person)
    
    if os.path.isdir(person_path):
        files = os.listdir(person_path)
        random.shuffle(files)
        
        total_files = len(files)
        train_count = int(0.7 * total_files)
        test_count = int(0.2 * total_files)
        valid_count = total_files - train_count - test_count

        train_files = files[:train_count]
        test_files = files[train_count:train_count + test_count]
        valid_files = files[train_count + test_count:]

        data_splits = {
            'train': train_files,
            'test': test_files,
            'valid': valid_files
        }

        # Copy per split
        for split, split_files in data_splits.items():
            split_person_dir = os.path.join(dataset_dir, split, person)
            os.makedirs(split_person_dir, exist_ok=True)
            
            for file in split_files:
                src_path = os.path.join(person_path, file)
                dest_path = os.path.join(split_person_dir, file)
                shutil.copy(src_path, dest_path)

print("Dataset berhasil di-split per orang!")
