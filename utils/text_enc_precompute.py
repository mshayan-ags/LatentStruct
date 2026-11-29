import os
import torch
import random
from PIL import Image, ImageDraw, ImageFont
from transformers import (
    CLIPTokenizer,
    CLIPTextModelWithProjection,
)
import json
import hashlib
from tqdm import tqdm
from typing import Tuple, List, Dict, Optional, Any
import cv2
import numpy as np

PLATFORM_PRESETS = {
    "default": {
        "safe_zones": [(0.1, 0.9, 0.85, 0.95)],
        "compression": {"quality": 95, "format": "JPEG"},
        "text_size_ratio": 0.03,
        "max_text_width": 0.9,
        "min_contrast": 4.5,
        "aspect_ratios": [(1024, 1024)],
        "is_story": False,
        "max_caption_length": 280,
        "emoji_interval": 0,
        "line_breaks": 0
    },
}

class EnhancedBrandKit:
    """Container for brand assets and style guidelines"""
    def __init__(
        self,
        name: str,
        logo_path: str,
        colors: Dict[str, List[int]],
        fonts: Dict[str, str],
        style_vectors: Optional[Dict[str, List[float]]] = None
    ):
        self.name = name
        self.logo_path = logo_path
        self.color_palettes = self._create_palette_variations(colors)
        self.fonts = fonts
        self.current_palette_idx = 0
        self.style_vectors = style_vectors or {}
        
        # Load logo with transparency
        self.logo_img = None
        self.logo_hash = None
        if logo_path and os.path.exists(logo_path):
            try:
                self.logo_img = Image.open(logo_path).convert("RGBA")
                self.logo_hash = hashlib.md5(self.logo_img.tobytes()).hexdigest()
            except Exception as e:
                print(f"Could not load logo: {e}")
        
        # Preload fonts to prevent runtime errors
        self.loaded_fonts = {}
        for font_type, font_path in self.fonts.items():
            try:
                if os.path.exists(font_path):
                    # Just verify we can load it
                    test_font = ImageFont.truetype(font_path, 12)
                    self.loaded_fonts[font_type] = font_path
                else:
                    print(f"Font not found: {font_path}")
            except Exception as e:
                print(f"Could not load font {font_path}: {e}")
    
    def add_style_vector(self, style_name: str, vector: List[float]):
        """Add a custom style vector for brand-specific styling"""
        self.style_vectors[style_name] = vector

    def _create_palette_variations(
        self, base_colors: Dict[str, List[int]]
    ) -> List[Dict[str, List[int]]]:
        """Create 3 variations of each brand color"""
        variations = []
        for i in range(3):
            variant = {}
            for name, color in base_colors.items():
                if i == 0:  # Original
                    variant[name] = color
                elif i == 1:  # Darker
                    variant[name] = [max(int(c * 0.85), 0) for c in color]
                else:  # Lighter
                    variant[name] = [min(int(c * 1.15), 255) for c in color]
            variations.append(variant)
        return variations

    def get_current_palette(self) -> Dict[str, List[int]]:
        """Rotate through color variations"""
        palette = self.color_palettes[self.current_palette_idx]
        self.current_palette_idx = (self.current_palette_idx + 1) % len(
            self.color_palettes
        )
        return palette

    def get_palette_tensor(self) -> torch.Tensor:
        """Current palette as normalized tensor"""
        palette = self.get_current_palette()
        colors = [palette["primary"], palette["secondary"], palette["accent"]]
        return torch.tensor(colors, dtype=torch.float32) / 255.0


class Campaign:
    """Container for marketing campaign parameters with A/B testing"""
    def __init__(
        self,
        name: str,
        brand: EnhancedBrandKit,
        objective: str,
        audience: str,
        cta_text: str,
        kpis: Dict[str, str],
        moodboard: Optional[List[str]] = None,
        competitors: Optional[List[str]] = None,
        locale: str = "en-US",
        use_face_detection: bool = False,
        meta_pixel_id: str = "",
        meta_page_id: str = "",
        ad_account_id: str = "",
        landing_page: str = "",
        location: str = "Karachi"
    ):
        self.name = name
        self.brand = brand
        self.objective = objective
        self.audience = audience
        self.cta_text = cta_text
        self.kpis = kpis
        self.moodboard = moodboard or []
        self.competitors = competitors or []
        self.locale = locale
        self.platform = self.objective.split("_")[0]
        self.aspect_ratio = self._get_aspect_ratio()
        self.meta_pixel_id = meta_pixel_id
        self.meta_page_id = meta_page_id
        self.ad_account_id = ad_account_id
        self.landing_page = landing_page
        self.location = location
        self.use_face_detection = use_face_detection
        
        # GDPR compliance flag
        self.gdpr_compliant = self.locale in ["en-GB", "fr-FR", "de-DE", "es-ES"]
        
        # A/B testing variations
        self.ab_test_groups = self._create_ab_test_groups()
        
        # Locale-specific adaptations
        self._apply_locale_adaptations()

    def _get_aspect_ratio(self) -> Tuple[int, int]:
        """Get platform-specific aspect ratio"""
        preset = PLATFORM_PRESETS.get(self.platform, PLATFORM_PRESETS["default"])
        return random.choice(preset["aspect_ratios"])
        
    def _create_ab_test_groups(self) -> List[Dict[str, Any]]:
        """Create A/B test variations for CTAs and design elements"""
        # Add pixel tracking to CTAs
        base_cta = self.cta_text
        if self.meta_pixel_id:
            base_cta = f"{self.cta_text}?utm_source=meta&utm_medium=ad&pixel={self.meta_pixel_id}"
        
        return [
            {
                "name": "Control",
                "cta": base_cta,
                "color_palette": 0,
                "font_style": "primary"
            },
            {
                "name": "Variation1",
                "cta": f"Virtual Tour Available?utm_source=meta&utm_medium=ad&pixel={self.meta_pixel_id}",
                "color_palette": 1,
                "font_style": "modern"
            },
            {
                "name": "Variation2",
                "cta": f"Financing Options?utm_source=meta&utm_medium=ad&pixel={self.meta_pixel_id}",
                "color_palette": 2,
                "font_style": "bold"
            },
            {
                "name": "Variation3",
                "cta": f"Exclusive Pre-Launch Pricing?utm_source=meta&utm_medium=ad&pixel={self.meta_pixel_id}",
                "color_palette": 1,
                "font_style": "minimal"
            }
        ]
    
    def _apply_locale_adaptations(self):
        """Apply locale-specific adaptations to campaign elements"""
        locale_adaptations = {
            "en-GB": {"cta_text": self.cta_text.replace("Apartment", "Flat")},
            "en-US": {"cta_text": self.cta_text.replace("Flat", "Apartment")},
            "fr-FR": {"cta_text": "Visite Privée Sur Rendez-vous"},
            "es-ES": {"cta_text": "Visita Privada Con Cita Previa"}
        }
        
        if self.locale in locale_adaptations:
            adaptation = locale_adaptations[self.locale]
            self.cta_text = adaptation["cta_text"]
            
            # Update A/B test groups
            for group in self.ab_test_groups:
                if group["name"] == "Control":
                    group["cta"] = self.cta_text


def precompute_text_embeddings(
    captions_file: str,
    output_dir: str,
    campaign: Campaign,
    tokenizer: CLIPTokenizer,
    enc1: CLIPTextModelWithProjection,
    enc2: CLIPTextModelWithProjection,
    batch_size: int = 8,
    device: str = "cuda:1"
):
    # Load the precomputed dataset
    with open(captions_file, "r") as f:
        data = json.load(f)
    samples = data
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Move models to device
    enc1 = enc1.to(device)
    enc2 = enc2.to(device)
    enc1.eval()
    enc2.eval()
    
    # Process in batches
    for i in tqdm(range(0, len(samples), batch_size), desc="Precomputing text embeddings"):
        batch_samples = samples[i:i + batch_size]
        batch_prompts = []
        
        # Build full prompts for the batch
        for sample in batch_samples:
            captions = sample["captions"]
            metadata = sample["metadata"]
            
            full_prompt = (
                f"REAL ESTATE FLYER FOR {campaign.audience}: {captions['technical']}. "
                f"OBJECTIVE: {campaign.objective}. "
                f"MARKETING: {captions['marketing']}. "
                f"DESIGN: {captions['aesthetic']}. "
                f"STYLE: {', '.join(metadata['style_tags'])}. "
                f"COMPONENTS: {', '.join(metadata['components'])}"
            )
            batch_prompts.append(full_prompt)
        
        # Tokenize and compute embeddings
        with torch.no_grad():
            inputs = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=tokenizer.model_max_length,
            ).to(device)
            
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            h1 = enc1(**inputs).last_hidden_state
            h2 = enc2(**inputs).last_hidden_state
        
        # Save embeddings for each sample in the batch
        for j, sample in enumerate(batch_samples):
            file_base = os.path.splitext(sample["file_name"])[0]
            output_path = os.path.join(output_dir, f"{file_base}.pt")
            
            
            text_embeddings = { 
                "h1": h1.to("cuda:1"),
                "h2": h2.to("cuda:1")
            }
            # Save both h1 and h2 tensors
            torch.save(text_embeddings, output_path)
    
    print(f"✅ Text embeddings saved to {output_dir}")


# =====================
# MAIN FUNCTION
# =====================
def main():
    # Mock configuration - replace with actual config loader
    config = {
        "training": {
            "batch_size": 2,  # Reduced for 12GB VRAM
            "epochs": 50,
            "learning_rate": 1e-5,
            "num_workers": 4,
            "max_train_steps": 10000,
            "grad_accum_steps": 4,
            "patience": 5
        },
        "paths": {
            "captions_file": "./data/precomputed_data.json",
            "image_dir": "./data/images_new",
            "output_dir": "output"
        }
    }
    cfg, paths = config["training"], config["paths"]
    
    # Initialize brand and campaign with enhanced details
    brand = EnhancedBrandKit(
        name="Metopolis Signature",
        logo_path="./data/Logos/Signature.png",
        colors={
            "primary": [0, 0, 0],
            "secondary": [244, 247, 249],
            "accent": [195, 190, 180],
        },
        fonts={
            "headline": "./data/fonts/Cinzel/Cinzel-VariableFont_wght.ttf",
            "body": "./data/fonts/Plus_Jakarta_Sans/PlusJakartaSans-Italic-VariableFont_wght.ttf",
        },
        # Add brand-specific style vectors
        style_vectors={
            0: torch.randn(1280),  # Vector for brand ID 0
            1: torch.randn(1280)   # Vector for brand ID 1
        }
    )

    campaign = Campaign(
        name="5 year payment plan",
        brand=brand,
        objective="instagram_story",
        audience="High-income professionals 35-55",
        cta_text="Private Viewing by Appointment",
        kpis={"CTR": ">3%", "Conversions": "100+"},
        moodboard=[
            "luxury high-rise buildings",
            "minimalist interior design",
            "golden hour photography"
        ],
        competitors=["Luxury Estates Inc", "Prime Properties Group"],
        locale="en-US",
        meta_pixel_id="1234567890",
        meta_page_id="987654321",
        ad_account_id="1122334455",
        landing_page="http://metropolissignature.com.pk",
        location="Karachi, Pakistan",
        use_face_detection=False,
    )
    # Text encoders and VAE
    tokenizer = CLIPTokenizer.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", subfolder="tokenizer",
    )
    enc1 = CLIPTextModelWithProjection.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", subfolder="text_encoder"
    ).to("cpu")
    enc2 = CLIPTextModelWithProjection.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", subfolder="text_encoder_2"
    ).to("cpu")

    # During training setup
    precompute_text_embeddings(
        captions_file=paths["captions_file"],  # From EnhancedFlyerDataset
        output_dir=os.path.join("./data", "text_embeddings"),
        campaign=campaign,
        tokenizer=tokenizer,
        enc1=enc1,
        enc2=enc2,
        batch_size=8,  # Adjust based on GPU memory
        device="cuda:0"
    )

if __name__ == "__main__":
    main()
