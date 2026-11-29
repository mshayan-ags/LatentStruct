import torch
import numpy as np
from PIL import Image
import cv2
import os
from transformers import DPTImageProcessor, DPTForDepthEstimation
from diffusers.utils import load_image
from torchvision import transforms
from diffusers import AutoencoderKL

# =====================
# CONFIGURATION
# =====================
BASE_RESOLUTION = 1024
NUM_LAYOUT_CLASSES = 9  # background, text, logo, face, cta, image_region, etc.

# Device
device = "cuda" if torch.cuda.is_available() else "cpu"

# SDXL VAE scaling factor
SDXL_LATENT_SCALE = 0.18215


# =====================
# DEPTH MAPS (DPT-Hybrid-MiDaS)
# =====================
def create_depth_maps(input_dir, output_dir):
    """Generate normalized 3-channel depth maps using DPT-Hybrid-MiDaS"""
    os.makedirs(output_dir, exist_ok=True)
    processor = DPTImageProcessor.from_pretrained("Intel/dpt-hybrid-midas")
    model = DPTForDepthEstimation.from_pretrained("Intel/dpt-hybrid-midas").to(device)

    transform = transforms.Compose([
        transforms.Resize((BASE_RESOLUTION, BASE_RESOLUTION), Image.BILINEAR),
    ])

    for img_file in os.listdir(input_dir):
        if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        try:
            image = load_image(os.path.join(input_dir, img_file)).convert("RGB")
            image = transform(image)

            inputs = processor(images=image, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
                depth = outputs.predicted_depth  # [1, H, W]

            # Resize + normalize
            depth = torch.nn.functional.interpolate(
                depth.unsqueeze(1), size=(128, 128),
                mode="bicubic", align_corners=False
            )  # [1,1,128,128]

            depth_min, depth_max = depth.min(), depth.max()
            depth = (depth - depth_min) / (depth_max - depth_min + 1e-8)

            # Convert to 3 channels
            depth = depth.repeat(1, 3, 1, 1)  # [1,3,128,128]

            # Save
            output_path = os.path.join(output_dir, f"{os.path.splitext(img_file)[0]}.pt")
            torch.save(depth.squeeze(0).cpu(), output_path)  # [3,128,128]
            print(f"✅ Depth map saved: {output_path}")

        except Exception as e:
            print(f"❌ Error processing {img_file} for depth: {e}")


# =====================
# EDGE MAPS (Canny)
# =====================
def create_edge_maps(input_dir, output_dir):
    """Generate 3-channel Canny edge maps with dilation for better structure"""
    os.makedirs(output_dir, exist_ok=True)

    for img_file in os.listdir(input_dir):
        if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue
        try:
            img_path = os.path.join(input_dir, img_file)
            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            image = cv2.resize(image, (BASE_RESOLUTION, BASE_RESOLUTION), interpolation=cv2.INTER_LINEAR)

            # Canny edges
            edges = cv2.Canny(image, threshold1=50, threshold2=150, L2gradient=True)

            # Enhance thin lines
            kernel = np.ones((2, 2), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=1)

            # Normalize [0,1]
            edges = edges.astype(np.float32) / 255.0
            edges = torch.from_numpy(edges).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

            # Resize to [128,128]
            edges = torch.nn.functional.interpolate(edges, size=(128, 128),
                                                    mode="bilinear", align_corners=False)

            # Expand to 3 channels
            edges = edges.repeat(1, 3, 1, 1)  # [1,3,128,128]

            # Save
            output_path = os.path.join(output_dir, f"{os.path.splitext(img_file)[0]}.pt")
            torch.save(edges.squeeze(0).cpu(), output_path)  # [3,128,128]
            print(f"✅ Edge map saved: {output_path}")

        except Exception as e:
            print(f"❌ Error processing {img_file} for edge: {e}")

# =====================
# LAYOUT MASKS (One-Hot Encoded)
# =====================
def create_layout_masks(input_dir, output_dir):
    """Generate one-hot layout masks for 9 semantic regions"""
    os.makedirs(output_dir, exist_ok=True)

    # Class IDs
    BG, TEXT, LOGO, FACE, CTA, IMAGE_AREA, WINDOW, DOOR, BALCONY = range(9)

    for img_file in os.listdir(input_dir):
        if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        image_path = os.path.join(input_dir, img_file)
        try:
            image = cv2.imread(image_path)
            image = cv2.resize(image, (BASE_RESOLUTION, BASE_RESOLUTION), interpolation=cv2.INTER_LINEAR)
            h, w = image.shape[:2]

            # Initialize layout as class ID map [H, W]
            layout = np.zeros((h, w), dtype=np.int64)

            # === Define semantic regions ===
            # 1. Text: top 20% and bottom 20%
            layout[:int(h * 0.2), :] = TEXT
            layout[int(h * 0.8):, :] = TEXT

            # 2. Logo: top-right corner
            logo_h, logo_w = h // 6, w // 6
            layout[:logo_h, -logo_w:] = LOGO

            # 3. CTA Button: center-bottom
            cta_h, cta_w = h // 10, w // 4
            cta_y = int(h * 0.7)
            cta_x = (w - cta_w) // 2
            layout[cta_y:cta_y + cta_h, cta_x:cta_x + cta_w] = CTA

            # 4. Architectural elements (mocked; use segmentation in production)
            # Simulate window pattern (grid in upper half)
            for row in range(1, 4):
                for col in range(1, 5):
                    win_h, win_w = h // 12, w // 10
                    y = int(h * 0.15) + row * (win_h + 10)
                    x = col * (win_w + 15)
                    if y + win_h < h // 2 and x + win_w < w:
                        layout[y:y + win_h, x:x + win_w] = WINDOW

            # Simulate door (center bottom)
            door_h, door_w = h // 8, w // 12
            door_y = int(h * 0.6)
            door_x = (w - door_w) // 2
            layout[door_y:door_y + door_h, door_x:door_x + door_w] = DOOR

            # Simulate balcony (below windows)
            balcony_y = int(h * 0.4)
            balcony_h = h // 20
            layout[balcony_y:balcony_y + balcony_h, :] = BALCONY

            # 5. Remaining image area
            bg_mask = (layout == 0)
            layout[bg_mask] = IMAGE_AREA  # Default to image area
            layout[~bg_mask & (layout == 0)] = BG  # Ensure no unassigned

            # Convert to one-hot [9, H, W]
            layout_onehot = torch.nn.functional.one_hot(
                torch.tensor(layout), num_classes=NUM_LAYOUT_CLASSES
            ).permute(2, 0, 1).float()  # [9, H, W]

            # Downsample to latent size
            layout_onehot_lowres = torch.nn.functional.interpolate(
                layout_onehot.unsqueeze(0),  # [1, 9, H, W]
                size=(128, 128),
                mode="nearest"
            ).squeeze(0)  # [9, 128, 128]

            output_path = os.path.join(output_dir, f"{os.path.splitext(img_file)[0]}.pt")
            torch.save(layout_onehot_lowres.cpu(), output_path)

            print(f"✅ Layout mask saved: {output_path}")

        except Exception as e:
            print(f"❌ Error processing {img_file} for layout: {e}")


# =====================
# LATENTS (SDXL VAE)
# =====================
def preprocess_images_to_latents(input_dir, output_dir):
    """Encode images to SDXL VAE latents with proper scaling"""
    os.makedirs(output_dir, exist_ok=True)

    vae = AutoencoderKL.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        subfolder="vae"
    ).to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize(BASE_RESOLUTION, transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(BASE_RESOLUTION),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    with torch.no_grad():
        for img_file in os.listdir(input_dir):
            if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            img_path = os.path.join(input_dir, img_file)
            try:
                pil_img = Image.open(img_path).convert("RGB")
                pil_img = pil_img.resize((BASE_RESOLUTION, BASE_RESOLUTION), Image.BILINEAR)

                img_tensor = preprocess(pil_img).unsqueeze(0).to(device)

                # Encode to latent space
                latents = vae.encode(img_tensor).latent_dist.sample()
                latents = latents * SDXL_LATENT_SCALE  # SDXL scaling

                # Downsample to [4, 128, 128] (already is, but ensure)
                latents_lowres = torch.nn.functional.interpolate(
                    latents,
                    size=(128, 128),
                    mode="bilinear",
                    align_corners=False
                )

                output_path = os.path.join(output_dir, f"{os.path.splitext(img_file)[0]}.pt")
                torch.save(latents_lowres.squeeze(0).cpu(), output_path)  # [4, 128, 128]

                print(f"✅ Latent saved: {output_path}")

            except Exception as e:
                print(f"❌ Error processing {img_file} for latent: {e}")


# =====================
# MAIN
# =====================
if __name__ == "__main__":
    input_dir = "data/images_new"
    os.makedirs("data", exist_ok=True)

    # Uncomment to run all
    create_depth_maps(input_dir, "data/depth_maps")
    create_edge_maps(input_dir, "data/edges")
    # create_layout_masks(input_dir, "data/layout_masks")
    # preprocess_images_to_latents(input_dir, "data/latents")

    print("✅ All preprocessing complete. Outputs saved to data/")