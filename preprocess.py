import os
import numpy as np
import json
from PIL import Image, UnidentifiedImageError
import string
from tqdm import tqdm

# Paths (Updated for Windows)
image_size = (256, 256)
linked_file = r"D:\hack\image_captions.txt"  # Ensure this file exists
output_folder = r"D:\hack\preprocessed_data"
os.makedirs(output_folder, exist_ok=True)

# Check if the image captions file exists
if not os.path.exists(linked_file):
    print(f"❌ Error: Caption file not found - {linked_file}")
    exit()

# Load image-caption mappings
data = []
with open(linked_file, "r", encoding="utf-8") as f:
    for line_number, line in enumerate(f, start=1):
        line = line.strip()  # Remove leading/trailing spaces
        if not line:  # Skip empty lines
            continue
        
        # Find the first occurrence of ".jpg" (or any valid image extension) and extract path correctly
        valid_extensions = [".jpg", ".jpeg", ".png"]  # Extend if needed
        split_index = -1
        for ext in valid_extensions:
            idx = line.lower().find(ext)
            if idx != -1:
                split_index = idx + len(ext)  # Ensure the extension is fully included
                break
        
        if split_index == -1:
            print(f"⚠️ Skipping malformed line {line_number}: {repr(line)}")
            continue

        # Extract the correctly formatted image path
        image_path = line[:split_index].strip()  # Stop at the correct extension
        captions = line[split_index + 1:].strip().split(" | ")  # Extract captions

        # Ensure correct path format for Windows
        image_path = os.path.normpath(image_path)

        # Check if image file exists before adding
        if os.path.exists(image_path):
            data.append((image_path, captions))
        else:
            print(f"⚠️ Warning: Image file not found - {image_path}")

# Check if any valid data was loaded
if not data:
    print("❌ No valid image-caption pairs found. Check file formatting.")
    exit()

# Function to preprocess text (captions)
def preprocess_caption(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))  # Remove punctuation
    return " ".join(text.split())  # Remove extra spaces

# Process images and captions
processed_data = []
for image_path, captions in tqdm(data, desc="Processing Data"):
    try:
        # Load and preprocess image
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = image.resize(image_size)
            image_array = np.array(image, dtype=np.float32) / 255.0  # Normalize (0-1)

        # Save preprocessed image as numpy array
        image_filename = os.path.splitext(os.path.basename(image_path))[0] + ".npy"
        image_output_path = os.path.join(output_folder, image_filename)
        np.save(image_output_path, image_array)

        # Preprocess all captions
        clean_captions = [preprocess_caption(c) for c in captions]

        # Store processed info
        processed_data.append({"image": image_filename, "captions": clean_captions})

    except UnidentifiedImageError:
        print(f"❌ Error: Unable to identify image format - {image_path}")
    except Exception as e:
        print(f"❌ Error processing {image_path}: {e}")

# Save processed captions as JSON
json_output_path = os.path.join(output_folder, "captions.json")
with open(json_output_path, "w", encoding="utf-8") as f:
    json.dump(processed_data, f, indent=4)

print(f"✅ Preprocessing complete! Processed data saved in: {output_folder}")
