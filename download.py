from datasets import load_dataset
import os
import requests
from PIL import Image
from io import BytesIO

# Define dataset name and save path
dataset_name = "jackyhate/text-to-image-2M"
split = "train"
save_path = "D:/hack/text-to-image2m"
max_images = 1000  # Set limit for images to download

# Ensure the save directory exists
os.makedirs(save_path, exist_ok=True)

print(f"📥 Downloading {max_images} images from {dataset_name}...")

# Load dataset metadata (streaming to avoid full dataset download)
dataset = load_dataset(dataset_name, split=split, streaming=True)

# File to store captions
caption_file = os.path.join(save_path, "captions.txt")

selected_images = 0
for sample in dataset:
    try:
        # Ensure both image URL and caption exist
        if "url" not in sample or "text" not in sample:
            continue

        image_url = sample["url"]
        caption = sample["text"]

        # Download the image
        response = requests.get(image_url, timeout=10)
        if response.status_code != 200:
            continue  # Skip if the image can't be downloaded

        # Save image
        image = Image.open(BytesIO(response.content))
        image_path = os.path.join(save_path, f"image_{selected_images}.jpg")
        image.save(image_path)

        # Save caption
        with open(caption_file, "a", encoding="utf-8") as f:
            f.write(f"{image_path}: {caption}\n")

        selected_images += 1
        if selected_images >= max_images:
            break

        if selected_images % 100 == 0:
            print(f"✅ {selected_images} images downloaded...")

    except Exception as e:
        print(f"⚠️ Error downloading image {selected_images}: {e}")
        continue

print(f"✅ Finished! Downloaded {selected_images} images to {save_path}")
