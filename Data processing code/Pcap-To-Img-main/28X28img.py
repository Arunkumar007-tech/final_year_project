import os
from PIL import Image
import numpy as np
from tqdm import tqdm

def reshape_image_to_28x28(image_path):
    """
    Read an image, reshape it to 28x28, and save it back
    """
    # Read the image
    img = Image.open(image_path)
    
    # Convert to numpy array
    img_array = np.array(img)
    
    # Flatten the array
    flattened = img_array.flatten()
    
    # Take only first 784 bytes (28*28)
    if len(flattened) >= 784:
        reshaped = flattened[:784]
    else:
        # Pad with zeros if less than 784
        reshaped = np.pad(flattened, (0, 784 - len(flattened)), 'constant')
    
    # Reshape to 28x28
    reshaped = reshaped.reshape(28, 28)
    
    # Convert back to image
    new_img = Image.fromarray(reshaped.astype('uint8'), mode='L')
    
    # Save back to same path (overwrite)
    new_img.save(image_path)

def process_directory(input_dir):
    """
    Process all PNG images in a directory and its subdirectories
    """
    # Walk through all subdirectories
    for root, dirs, files in os.walk(input_dir):
        png_files = [f for f in files if f.endswith('.png')]
        
        if png_files:
            print(f"Processing folder: {root}")
            
            for filename in tqdm(png_files):
                file_path = os.path.join(root, filename)
                try:
                    reshape_image_to_28x28(file_path)
                except Exception as e:
                    print(f"Error processing {file_path}: {e}")

if __name__ == '__main__':
    # Input directory containing images
    input_directory = "4_Image"
    
    print(f"Starting to reshape images in: {input_directory}")
    process_directory(input_directory)
    print("Done! All images have been reshaped to 28x28")