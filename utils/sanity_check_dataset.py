import json, os, re
from collections import Counter
from PIL import Image
from tqdm import tqdm

import torch
import clip
from torchvision import transforms

# CONFIG
JSON_PATH = "captions_v2.json"
IMAGE_DIR = "path/to/images"
CONDITION_DIR = "path/to/conditions"  # if using ControlNet
SAVE_CLEANED = True
SAVE_WEAK_CAPTIONS = True
CLIP_SCORE_THRESHOLD = 0.25  # adjust as needed

device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, preprocess = clip.load("ViT-B/32", device=device)

REQUIRED_FIELDS = ["brand", "caption", "objective", "audience", "theme"]

def is_caption_valid(caption: str) -> bool:
    return len(caption.strip()) > 10 and not re.match(r"^\s*$", caption)

def compute_clip_score(image_path: str, caption: str) -> float:
    try:
        image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
        text = clip.tokenize([caption]).to(device)
        with torch.no_grad():
            image_features = clip_model.encode_image(image)
            text_features = clip_model.encode_text(text)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            score = (image_features @ text_features.T).item()
        return round(score, 4)
    except Exception as e:
        print(f"[CLIP ERROR] {image_path}: {e}")
        return -1

def main():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    missing_fields, empty_fields, invalid_captions = {}, [], []
    missing_images, missing_conditions, weak_clip_captions = [], [], []
    brand_dist, objective_dist, theme_dist, audience_dist = Counter(), Counter(), Counter(), Counter()
    cleaned_data = {}

    print("\n🔍 Running full dataset scan with CLIP scoring...")
    for fname, entry in tqdm(data.items()):
        if not all(field in entry for field in REQUIRED_FIELDS):
            missing_fields[fname] = [f for f in REQUIRED_FIELDS if f not in entry]
            continue

        brand = entry["brand"].strip().lower()
        objective = entry["objective"].strip().lower()
        audience = entry["audience"].strip().lower()
        theme = entry["theme"].strip().lower()
        caption = entry["caption"].strip()

        if not all([brand, objective, audience, theme, caption]):
            empty_fields.append(fname)
        if not is_caption_valid(caption):
            invalid_captions.append((fname, caption))

        img_path = os.path.join(IMAGE_DIR, fname)
        if not os.path.exists(img_path):
            missing_images.append(fname)
            continue

        clip_score = compute_clip_score(img_path, caption)
        if clip_score < CLIP_SCORE_THRESHOLD:
            weak_clip_captions.append((fname, clip_score, caption))

        if "condition" in entry:
            cond_path = os.path.join(CONDITION_DIR, entry["condition"])
            if not os.path.exists(cond_path):
                missing_conditions.append(fname)

        brand_dist[brand] += 1
        objective_dist[objective] += 1
        audience_dist[audience] += 1
        theme_dist[theme] += 1

        cleaned_data[fname] = {
            "brand": brand,
            "caption": caption,
            "objective": objective,
            "audience": audience,
            "theme": theme,
            "clip_score": clip_score,
            **({ "condition": entry["condition"] } if "condition" in entry else {})
        }

    # Summary
    print(f"\n✅ Total valid samples: {len(cleaned_data)}")
    print(f"❌ Missing fields: {len(missing_fields)}")
    print(f"⚠️ Empty fields: {len(empty_fields)}")
    print(f"⚠️ Invalid captions: {len(invalid_captions)}")
    print(f"🖼️ Missing images: {len(missing_images)}")
    print(f"📉 Weak CLIP captions (< {CLIP_SCORE_THRESHOLD}): {len(weak_clip_captions)}")

    print("\n--- Label Distributions ---")
    print(f"Brands: {brand_dist}")
    print(f"Objectives: {objective_dist}")
    print(f"Audiences: {audience_dist}")
    print(f"Themes: {theme_dist}")

    if SAVE_CLEANED:
        with open("captions_cleaned_clip.json", "w", encoding="utf-8") as f:
            json.dump(cleaned_data, f, indent=2)
        print("\n✅ Saved cleaned + scored dataset as 'captions_cleaned_clip.json'")

    if SAVE_WEAK_CAPTIONS:
        with open("weak_captions.txt", "w", encoding="utf-8") as f:
            for fname, score, cap in weak_clip_captions:
                f.write(f"{fname} [{score}]: {cap}\n")
        print("⚠️ Saved weak caption report as 'weak_captions.txt'")

if __name__ == "__main__":
    main()
