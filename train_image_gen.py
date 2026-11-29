# python scripts/train_image_gen.py  --resume_dir outputs/sdxl/final  --resume_step 5600   --save_ema


import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils as vutils
from PIL import Image
from tqdm import tqdm
from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    DDPMScheduler,
    ControlNetModel,
)
from transformers import CLIPTokenizer, CLIPTextModelWithProjection
from accelerate import Accelerator
from peft import get_peft_model, LoraConfig
from diffusers.utils import is_xformers_available
from bitsandbytes.optim import AdamW8bit
from torch_ema import ExponentialMovingAverage
import gc
import argparse
import random
import numpy as np
import time
import cv2
from load_config import load_config
from log_to_mongo import log_training_run

# Constants
RESOLUTION = 512
VALIDATION_PROMPTS = [
    "A high-rise apartment building with rooftop gardens and glass walls in Hyderabad.",
    "A 3D marketing render showing a residential complex with parked cars and green landscaping.",
    "A luxury apartment flyer with branding, design features, and a modern city background.",
]


# Utilities
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FlyerDataset(Dataset):
    def __init__(self, caption_file, image_dir, resolution=RESOLUTION):
        with open(caption_file, "r") as f:
            self.data = json.load(f)
        self.image_dir = image_dir
        self.transform = transforms.Compose(
            [
                transforms.Resize((resolution, resolution)),
                transforms.ColorJitter(0.1, 0.1, 0.1, 0.1),
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomAffine(10),
                transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ]
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img = Image.open(os.path.join(self.image_dir, item["file_name"])).convert("RGB")
        img = self.transform(img)

        edge_path = os.path.join("edges", f"{item['file_name']}.pt")
        if not os.path.exists(edge_path):
            raise FileNotFoundError(f"Edge file not found: {edge_path}")

        edge = torch.load(edge_path)
        return {"image": img, "caption": item["caption"], "controlnet": edge}


def dynamic_time_ids(h, w, device):
    return torch.tensor([[h, w, 0, 0, h, w]], device=device)


def save_checkpoint(model_dir, unet, proj, optim, proj_optim, ema):
    os.makedirs(model_dir, exist_ok=True)
    torch.save(
        {
            "unet": unet.state_dict(),
            "proj": proj.state_dict(),
            "optim": optim.state_dict(),
            "proj_optim": proj_optim.state_dict(),
            "ema": ema.state_dict(),
        },
        os.path.join(model_dir, "checkpoint.pth"),
    )


def resume_from_checkpoint(
    unet, proj, optimizer, resume_dir, device, proj_optimizer, ema
):
    checkpoint_path = os.path.join(resume_dir, "checkpoint.pth")
    if os.path.exists(checkpoint_path):
        print(f"\n🔁 Resuming from checkpoint: {resume_dir}")
        state = torch.load(checkpoint_path, map_location="cpu")
        unet.load_state_dict(state["unet"])
        proj.load_state_dict(state["proj"])
        optimizer.load_state_dict(state["optim"])
        proj_optimizer.load_state_dict(state["proj_optim"])
        ema.load_state_dict(state["ema"])
    return unet, proj


def generate_validations(step, out_dir, models, device):
    unet, vae, tokenizer, enc1, enc2, proj, controlnet, scheduler = models
    unet.eval()
    scheduler.set_timesteps(50)
    imgs = []
    for prompt in VALIDATION_PROMPTS:
        inp = tokenizer(prompt, return_tensors="pt").to(device)
        h1, h2 = enc1(**inp).last_hidden_state, enc2(**inp).last_hidden_state
        hidden = torch.cat([h1, h2], dim=-1)
        pooled = proj(hidden[:, 0])
        t_ids = dynamic_time_ids(RESOLUTION, RESOLUTION, device)
        latent = torch.randn(1, 4, RESOLUTION // 8, RESOLUTION // 8, device=device)
        dummy = torch.zeros(1, 3, RESOLUTION, RESOLUTION, device=device)
        down, mid = controlnet(
            latent,
            scheduler.timesteps[0].unsqueeze(0).to(device),
            encoder_hidden_states=hidden,
            controlnet_cond=dummy,
            conditioning_scale=1.0,
        ).to_tuple()
        for t in scheduler.timesteps:
            noise_pred = unet(
                latent,
                torch.tensor([t], device=device),
                encoder_hidden_states=hidden,
                added_cond_kwargs={
                    "text_embeds": pooled,
                    "time_ids": t_ids,
                    "down_block_additional_residuals": down,
                    "mid_block_additional_residual": mid,
                },
            ).sample
            latent = scheduler.step(noise_pred, t, latent).prev_sample
        img = vae.decode(latent / 0.18215).sample
        img = ((img / 2) + 0.5).clamp(0, 1)[0].cpu()
        vutils.save_image(img, os.path.join(out_dir, f"{prompt[:40]}.png"))
        imgs.append(img)
    vutils.save_image(
        vutils.make_grid(imgs, nrow=2), os.path.join(out_dir, f"val_{step}.png")
    )
    unet.train()


def main():
    seed_everything()
    args = argparse.ArgumentParser()
    args.add_argument("--resume_dir", type=str, default=None)
    args.add_argument("--resume_step", type=int, default=0)
    args.add_argument("--save_ema", action="store_true")
    opts = args.parse_args()

    config = load_config()
    cfg, paths = config["training"], config["paths"]
    cfg["batch_size"] = 1

    accelerator = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=1)
    device = accelerator.device

    tokenizer = CLIPTokenizer.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", subfolder="tokenizer"
    )
    enc1 = CLIPTextModelWithProjection.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", subfolder="text_encoder"
    ).to(device)
    enc2 = CLIPTextModelWithProjection.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", subfolder="text_encoder_2"
    ).to(device)
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", subfolder="vae"
    ).to(device)
    controlnet = ControlNetModel.from_pretrained(
        "diffusers/controlnet-canny-sdxl-1.0", torch_dtype=torch.float16
    ).to(device)
    unet = UNet2DConditionModel.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", subfolder="unet"
    )

    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=16,
        target_modules=["to_q", "to_k", "to_v", "ff.net.0.proj", "ff.net.2"],
    )
    unet = get_peft_model(unet, lora_cfg)
    unet.enable_gradient_checkpointing()
    if is_xformers_available():
        unet.enable_xformers_memory_efficient_attention()
    unet.to(device).train()

    controlnet.enable_gradient_checkpointing()
    torch.cuda.empty_cache()
    gc.collect()
    for module in [enc1, enc2, vae]:
        module.requires_grad_(False)

    scheduler = DDPMScheduler.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", subfolder="scheduler"
    )
    scheduler.set_timesteps(250)
    ds = FlyerDataset(paths["captions_file"], paths["image_dir"], RESOLUTION)
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=4)

    with torch.inference_mode():
        dummy = tokenizer(["test"], return_tensors="pt").to(device)
        h1, h2 = enc1(**dummy).last_hidden_state, enc2(**dummy).last_hidden_state
        hidden = torch.cat([h1, h2], dim=-1)
        hidden = hidden.to(device)
    proj = torch.nn.Linear(hidden.shape[-1], 1280).to(device)

    optim = AdamW8bit(unet.parameters(), lr=float(cfg["learning_rate"]))
    proj_optim = AdamW8bit(proj.parameters(), lr=float(cfg["learning_rate"]) * 5)
    ema = ExponentialMovingAverage(unet.parameters(), decay=0.999)

    unet, dl, optim, proj, proj_optim = accelerator.prepare(
        unet, dl, optim, proj, proj_optim
    )

    step = opts.resume_step
    if opts.resume_dir:
        unet, proj = resume_from_checkpoint(
            unet, proj, optim, opts.resume_dir, device, proj_optim, ema
        )

    best_loss = float("inf")
    wait = 0

    for epoch in range(17, cfg["epochs"]):
        start_time = time.time()
        losses = []
        for batch in tqdm(dl):
            pixel = batch["image"].to(device)
            control = batch["controlnet"].to(device)
            prompts = batch["caption"]

            with torch.no_grad():
                latents = vae.encode(pixel).latent_dist.sample() * 0.18215
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0,
                    scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=device,
                )

                noisy = scheduler.add_noise(latents, noise, timesteps)

                clip_in = tokenizer(
                    prompts,
                    padding="max_length",
                    truncation=True,
                    max_length=77,
                    return_tensors="pt",
                ).to(device)
                h1 = enc1(**clip_in).last_hidden_state
                h2 = enc2(**clip_in).last_hidden_state
                hidden = torch.cat([h1, h2], dim=-1)
                t_ids = dynamic_time_ids(RESOLUTION, RESOLUTION, device).repeat(
                    latents.shape[0], 1
                )

            with accelerator.autocast():
                pooled = proj(hidden[:, 0])  # ✅ moved inside autocast

                down, mid = controlnet(
                    noisy,
                    timesteps,
                    encoder_hidden_states=hidden,
                    controlnet_cond=control,
                    conditioning_scale=1.0,
                    added_cond_kwargs={"text_embeds": pooled, "time_ids": t_ids},
                ).to_tuple()

                noise_pred = unet(
                    noisy,
                    timesteps,
                    encoder_hidden_states=hidden,
                    added_cond_kwargs={
                        "text_embeds": pooled,
                        "time_ids": t_ids,
                        "down_block_additional_residuals": down,
                        "mid_block_additional_residual": mid,
                    },
                ).sample

                loss = F.mse_loss(noise_pred, noise)

            if not torch.isfinite(loss):
                print(f"⚠ Invalid loss detected at step {step}, skipping.")
                continue

            # Print norm statistics and loss for this step
            # conv_out_norm = unet.conv_norm_out.weight.norm().item()
            # down_block_norm = unet.down_blocks[0].resnets[0].norm1.weight.norm().item()
            # mid_block_norm = unet.mid_block.attentions[0].norm.weight.norm().item()
            # proj_norm = proj.weight.norm().item()
            print(
                f"🔍 Step {step} | Epoch {epoch+1} | Loss: {loss.item():.4f} ",
                flush=True,
            )

            accelerator.backward(loss)
            if accelerator.sync_gradients:
                optim.step()
                proj_optim.step()
                ema.update()
                optim.zero_grad(set_to_none=True)
                proj_optim.zero_grad(set_to_none=True)

            losses.append(loss.item())
            accelerator.wait_for_everyone()
            gc.collect()
            torch.cuda.empty_cache()
            step += 1
            if step >= cfg["max_train_steps"]:
                break
        end_time = time.time()
        duration = end_time - start_time
        print(f"Epoch {epoch+1}/{cfg['epochs']} completed.")
        print(
            f"  Start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}"
        )
        print(
            f"  End time:   {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}"
        )
        print(f"  Duration:   {duration:.2f} seconds")
        print(f"  Average loss: {np.mean(losses):.4f}")

        # End of epoch logic: save, early stopping, validation
        if losses:
            mean_epoch_loss = sum(losses) / len(losses)
            if mean_epoch_loss < best_loss:
                best_loss = mean_epoch_loss
                wait = 0
            else:
                wait += 1
                if wait >= cfg.get("patience", 5):
                    print("⏹ Early stopping triggered.")
                    break

        print(
            f"✅ Epoch {epoch+1} finished in {(time.time() - start_time)/60:.2f} minutes\n"
        )
        epoch_out = os.path.join(paths["output_dir"], f"epoch-{epoch}")
        os.makedirs(epoch_out, exist_ok=True)
        unet.save_pretrained(epoch_out)
        torch.save(
            {
                "unet": unet.state_dict(),
                "proj": proj.state_dict(),
                "optim": optim.state_dict(),
                "proj_optim": proj_optim.state_dict(),
                "ema": ema.state_dict(),
            },
            os.path.join(epoch_out, "checkpoint.pth"),
        )
        # Optionally generate validation images if you have a function for it
        # generate_validation_images(unet, vae, tokenizer, enc1, enc2, proj, device, step, epoch_out)
        if opts.save_ema:
            ema.restore(unet.parameters())

    final = os.path.join(paths["output_dir"], "final")
    unet.save_pretrained(final)
    torch.save(proj.state_dict(), os.path.join(final, "proj.pth"))
    log_training_run(
        "sdxl-flyer-lora",
        os.path.basename(paths["captions_file"]),
        {"loss": best_loss, "steps": step},
    )
    print("✅ Training complete.")


if __name__ == "__main__":
    main()
