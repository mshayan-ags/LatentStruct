import os

# Define folder structure
folders = [
    "FlyerGenAI/data/scraped",
    "FlyerGenAI/data/processed",
    "FlyerGenAI/data/images",
    "FlyerGenAI/models/sdxl_finetuned",
    "FlyerGenAI/models/blip2_finetuned",
    "FlyerGenAI/mongo",
    "FlyerGenAI/notebooks",
    "FlyerGenAI/scripts",
    "FlyerGenAI/webapp",
]

# Define empty files with their initial content
files = {
    "FlyerGenAI/data/captions.json": "[]",
    "FlyerGenAI/mongo/schema.md": "# MongoDB Collection Schema\n\n- training_runs\n- inference_logs\n",
    "FlyerGenAI/notebooks/analysis.ipynb": "",  # can be created in notebook editor
    "FlyerGenAI/scripts/train_image_gen.py": "# Train Stable Diffusion XL on flyer dataset\n",
    "FlyerGenAI/scripts/train_caption_model.py": "# Train BLIP-2 on flyer dataset\n",
    "FlyerGenAI/scripts/scrape_flyers.py": "# Scrape flyer-style images and captions\n",
    "FlyerGenAI/scripts/preprocess.py": "# Resize and clean scraped flyer data\n",
    "FlyerGenAI/scripts/infer_image.py": "# Generate flyer from text prompt\n",
    "FlyerGenAI/scripts/infer_caption.py": "# Generate caption from flyer image\n",
    "FlyerGenAI/scripts/log_to_mongo.py": "# Log inference/training metadata to MongoDB\n",
    "FlyerGenAI/scripts/scheduler.py": "# Scheduled retraining trigger\n",
    "FlyerGenAI/webapp/app.py": "# Web interface or API using FastAPI or Flask\n",
    "FlyerGenAI/requirements.txt": "# Project dependencies\n",
    "FlyerGenAI/.env": "# Add HUGGINGFACE_TOKEN, MONGO_URI, etc.\n",
    "FlyerGenAI/config.yaml": "model:\n  base: stabilityai/stable-diffusion-xl-base-1.0\n  vae: madebyollin/sdxl-vae-fp16-fix\n  captioner: Salesforce/blip2-flan-t5-xl\n  resolution: 1024\n",
    "FlyerGenAI/README.md": "# FlyerGenAI\n\nAI pipeline for generating and captioning flyer-style images.",
}

# Create folders
for folder in folders:
    os.makedirs(folder, exist_ok=True)

# Create files with initial content
for path, content in files.items():
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

print("✅ FlyerGenAI project structure created.")
