import os
from PIL import Image

def convert_to_greyscale(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for root, dirs, files in os.walk(input_folder):
        for file in files:
            file_path = os.path.join(root, file)
            
            # Check if the file is an image
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                relative_path = os.path.relpath(root, input_folder)
                output_subfolder = os.path.join(output_folder, relative_path)

                if not os.path.exists(output_subfolder):
                    os.makedirs(output_subfolder)

                output_file_path = os.path.join(output_subfolder, file)
                
                # Open and convert image to greyscale
                try:
                    with Image.open(file_path) as img:
                        grey_img = img.convert("L")
                        grey_img.save(output_file_path)
                        print(f"Converted: {file_path} -> {output_file_path}")
                except Exception as e:
                    print(f"Error processing {file_path}: {e}")

# Define the input and output folder paths
input_folder = "dataset"  # Replace with your dataset folder path
output_folder = "dataset_grey"  # Replace with your desired output folder path

# Run the function
convert_to_greyscale(input_folder, output_folder)
