import os
import json
import random
import time
from PIL import Image
from tqdm import tqdm
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from transformers import Blip2Processor, Blip2ForConditionalGeneration

# Paths
image_dir = "./data/images_new"
output_json = "captions_new.json"

# Load BLIP2 (visual description)
blip2_processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b",torch_dtype=torch.float16)
blip2_model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b", torch_dtype=torch.float16
).to("cuda:1")

# Load BLIP1 (short caption)
blip1_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base",torch_dtype=torch.float16)
blip1_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base",torch_dtype=torch.float16
).to("cuda:0")


# Prompt improvements for better BLIP2 results
blip2_prompts = [
    "What is the setting and subject of this architectural image?",
    "Describe the design elements, materials, and textures.",
    "How is lighting used to enhance the visual impact?",
    "What perspective or angle is this image captured from?"
]

INTRO_TEMPLATES = [
    "A cinematic depiction of",
    "An intricately detailed view of",
    "A lifelike architectural scene showcasing",
    "An artistic visualization of",
    "A concept image highlighting",
    "A realistic portrayal of",
    "A visually compelling design of",
    "A polished architectural composition featuring",
    "A styled presentation of",
    "A beautifully crafted view of",
    "An immersive perspective of",
    "A creative visual interpretation of",
    "A refined expression of architectural intent in",
    "An elegantly designed snapshot of",
    "A layout that captures the design language of",
    "A promotional scene displaying",
    "An engaging presentation of",
    "A thoughtfully framed perspective of",
    "An urban lifestyle depiction centered on",
    "A design-focused illustration of",
    "A professional representation of",
    "A vibrant architectural composition emphasizing",
    "An elegant showcase of structure and space in",
    "A branding-oriented visualization of",
    "A clean and modern portrayal of",
    "A context-aware illustration of",
    "A design narrative focused on",
    "A visually enriched view into",
    "An architectural experience highlighting",
    "A scene conveying depth, light, and proportion in",
    "A marketing-forward perspective of",
    "A vision-rich snapshot of",
    "A refined take on structural harmony in",
    "An identity-driven visual frame of",
    "A minimalist composition reflecting the core of",
    "A high-clarity representation of",
    "An emotive image showcasing spatial intent in",
    "An expertly lit view revealing the beauty of",
    "A brand-conscious spatial visualization of",
    "An image emphasizing architectural flow and rhythm in",
    "A detail-forward composition of",
    "An environment-driven visual context of",
    "A styled architectural highlight focusing on",
    "A serene and cohesive perspective of",
    "A well-balanced conceptual scene featuring",
    "An urban-inspired visual focus on",
    "A designer-curated showcase of",
    "A clarity-focused architectural glimpse into",
    "A structured and expressive portrayal of",
    "A visual that communicates architectural intent in"
]


PROJECT_ENDINGS = [
    "capturing the essence of the Metropolis Signature vision by Motiwala Builders.",
    "reflecting timeless design blended with modern urban living.",
    "highlighting innovative planning, sustainability, and elegance.",
    "showcasing the bold architectural identity of Metropolis Signature.",
    "designed with a harmonious balance of luxury and livability.",
    "expressing the architectural ambition behind future-ready communities.",
    "bringing to life the sophistication of contemporary real estate aesthetics.",
    "emphasizing form, function, and lifestyle in one unified concept.",
    "demonstrating upscale city living rooted in thoughtful design.",
    "merging architectural clarity with urban vibrance.",
    "crafted to inspire confidence in premium real estate buyers.",
    "symbolizing next-generation residential innovation and scale.",
    "bridging the gap between artful design and practical use.",
    "portraying the future of city-centric vertical living.",
    "celebrating iconic design made for modern families.",
    "enabling refined lifestyles within elegant spaces.",
    "positioned as a hallmark of luxury and comfort.",
    "tailored for discerning urban investors and dwellers alike.",
    "crafted to fit perfectly into the modern skyline.",
    "redefining how we visualize home in a dense urban future.",
    "grounded in purpose-driven architecture and aesthetics.",
    "evoking feelings of openness, space, and serenity.",
    "rooted in timeless structural intelligence and elegance.",
    "embodying a seamless blend of design and innovation.",
    "representing the perfect synergy between lifestyle and layout.",
    "bringing new dimensions to architectural storytelling.",
    "inviting you into a world of prestige and poise.",
    "setting new benchmarks in visual real estate marketing.",
    "built on a vision of comfort, connectivity, and class.",
    "reshaping the horizon with contemporary minimalism.",
    "aligning with a broader mission of sustainable development.",
    "curated for a premium urban narrative experience.",
    "standing as a testament to creative collaboration.",
    "illustrating the narrative of modern urban evolution.",
    "offering a bold perspective on luxury dwelling.",
    "framing the vision of aspirational architecture.",
    "supporting smart-living integration and clean form.",
    "reviving the tradition of grand design with a modern twist.",
    "resonating with the spirit of high-value investment.",
    "offering a lifestyle deeply connected to form and flow.",
    "tailored to blend with nature and high-tech living.",
    "making a compelling case for iconic urban identity.",
    "unfolding architectural elegance across vertical lines.",
    "presenting artistic lines with engineering brilliance.",
    "channeling design excellence through a clean footprint.",
    "illuminating the potential of inner-city comfort.",
    "manifesting the future of responsible architecture.",
    "conceptualized as a haven of clarity and convenience.",
    "bringing structure and soul into a single compelling view.",
    "supporting multi-functional living with refined geometry.",
    "anchored in purpose, pride, and presentation."
]

# Collect images
image_files = sorted([
    f for f in os.listdir(image_dir)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
])

captions_data = []

for i, file in enumerate(tqdm(image_files)):
    try:
        new_name = f"image_{i:01d}.jpg"
        old_path = os.path.join(image_dir, file)
        new_path = os.path.join(image_dir, new_name)

        # # Rename file
        os.rename(old_path, new_path)
        image = Image.open(new_path).convert("RGB")

        if image.getbbox() is None:
            continue  # Skip empty images

        # Short caption (BLIP1)
        caption_inputs = blip1_processor(images=image, return_tensors="pt").to("cuda:0")
        caption_output = blip1_model.generate(**caption_inputs, max_new_tokens=40)
        base_caption = blip1_processor.decode(caption_output[0], skip_special_tokens=True).strip().capitalize()

        if base_caption.lower() in ["a building", "an image", "a photo", "an object"] or len(base_caption.split()) < 4:
            base_caption = "A modern architectural structure"

        # Description generation (BLIP2)
        visual_chunks = []
        for prompt in blip2_prompts:
            for _ in range(2):  # Try up to 2 times
                try:
                    inputs = blip2_processor(images=image, text=prompt, return_tensors="pt").to("cuda:1")
                    outputs = blip2_model.generate(**inputs, max_new_tokens=150)
                    visual_chunks.append(
                        blip2_processor.decode(outputs[0], skip_special_tokens=True).strip()
                    )
                    break
                except Exception as e:
                    print(f"🔁 Retry BLIP2 for {new_name}: {e}")
                    time.sleep(1)

        # Combine description
        visual_description = " ".join(visual_chunks)

        # Final caption
        intro = random.choice(INTRO_TEMPLATES)
        ending = random.choice(PROJECT_ENDINGS) if random.random() < 0.2 else "highlighting refined architectural visuals and urban integration."
        full_caption = f"{intro} {base_caption.lower()}, {ending}"

        print(f"🖼️ {new_name} => {full_caption}")

        # Save result
        captions_data.append({
            "file_name": new_name,
            "caption": full_caption,
            "description": visual_description  # ✅ actual generated content
        })

    except Exception as e:
        print(f"⚠️ Skipped {new_name} due to error: {e}")

# Save JSON
with open(output_json, "w", encoding="utf-8") as f:
    json.dump(captions_data, f, indent=2)

print(f"\n✅ Captions saved to {output_json}")
