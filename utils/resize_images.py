from PIL import Image
import os

def resize_all_images(image_dir, resolution=1024):
    for fn in os.listdir(image_dir):
        path = os.path.join(image_dir, fn)
        try:
            img = Image.open(path).convert("RGB")
            img = img.resize((resolution, resolution), Image.BICUBIC)
            img.save(path)
        except Exception as e:
            print(f"⚠️ Could not process {fn}: {e}")

if __name__ == "__main__":
    image_dir = "data/images"
    resolution = 1024  # Set your desired resolution here
    resize_all_images(image_dir, resolution)
    print("✅ All images resized to", resolution, "x", resolution)