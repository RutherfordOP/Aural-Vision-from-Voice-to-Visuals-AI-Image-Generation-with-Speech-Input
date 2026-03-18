import json
import os

# Define paths
image_folder = "D:\\hack\\text-to-image2m\\val2017"  # Change to your actual image folder path
json_file = "D:\\hack\\text-to-image2m\\annotations\\captions_val2017.json"  # Change to actual path
output_file = "D:\\hack\\image_captions.txt"  # Output file to store links

# Load JSON data
with open(json_file, "r", encoding="utf-8") as f:
    data = json.load(f)

# Create a dictionary mapping image_id to captions
image_captions = {}
for entry in data["annotations"]:
    image_id = entry["image_id"]
    caption = entry["caption"]

    # Convert ID to filename format
    image_filename = f"{image_id:012d}.jpg"  # Ensures the ID is zero-padded to 12 digits
    if image_filename not in image_captions:
        image_captions[image_filename] = []
    image_captions[image_filename].append(caption)

# Write the linked image-captions to a file
with open(output_file, "w", encoding="utf-8") as f:
    for image_name, captions in image_captions.items():
        image_path = os.path.join(image_folder, image_name)
        if os.path.exists(image_path):  # Ensure image exists before adding
            captions_text = " | ".join(captions)  # Join multiple captions
            f.write(f"{image_path}: {captions_text}\n")

print(f"✅ Image-caption mapping saved to {output_file}")
