import os
import json
import torch
import numpy as np
import re
import time
import logging
from logging.handlers import RotatingFileHandler
import sys
import shutil

from diffusers import StableDiffusionPipeline, AutoencoderKL
from transformers import CLIPTokenizer, CLIPProcessor, CLIPModel
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torch.optim import AdamW
from PIL import Image
from ema_pytorch import EMA
import torch.nn.functional as F

# Check for optional dependencies
try:
    from lpips import LPIPS
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False
    print("⚠️ LPIPS package not found. Using MSE as alternative.")

try:
    from pytorch_msssim import ssim
    SSIM_AVAILABLE = True
except ImportError:
    SSIM_AVAILABLE = False
    print("⚠️ pytorch_msssim package not found. Using PSNR as alternative.")

# Setup logging
def setup_logging():
    logger = logging.getLogger("Stable_Diffusion_Training")
    logger.setLevel(logging.INFO)
    handler = RotatingFileHandler("training.log", maxBytes=10*1024*1024, backupCount=1)
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(console_handler)
    return logger

# Memory management helpers
def clear_cuda_cache(logger):
    torch.cuda.empty_cache()
    logger.info(f"Cleared CUDA cache, memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

def device_to_cpu(model, logger):
    model = model.to("cpu")
    clear_cuda_cache(logger)
    return model

# Directory management
def ensure_directory(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def ensure_empty_directory(directory):
    if os.path.exists(directory):
        shutil.rmtree(directory)
    os.makedirs(directory)

# Alternative metrics
def calculate_psnr(img1, img2):
    mse = F.mse_loss(img1, img2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

def simple_perceptual_loss(img1, img2):
    scales = [1, 2, 4, 8]
    loss = 0.0
    for scale in scales:
        if scale > 1:
            h, w = img1.shape[2] // scale, img1.shape[3] // scale
            img1_down = F.interpolate(img1, size=(h, w), mode='bilinear')
            img2_down = F.interpolate(img2, size=(h, w), mode='bilinear')
        else:
            img1_down, img2_down = img1, img2
        loss += F.mse_loss(img1_down, img2_down)
    return loss / len(scales)

# Dataset paths
dataset_paths = [
    r"D:\Users\Rushank\Amrita\Amrita\SEM_6\NNDL\Hackathon\preprocessed_data_old\preprocessed_data_old",
    r"D:\Users\Rushank\Amrita\Amrita\SEM_6\NNDL\Hackathon\preprocessed_image\preprocessed_image"
]

# Output paths
output_base_dir = r"D:\Users\Rushank\Amrita\Amrita\SEM_6\NNDL\Hackathon\outputs"
models_dir = os.path.join(output_base_dir, "models")
results_dir = os.path.join(output_base_dir, "results")

# CLIP setup
def setup_clip_model(device, logger):
    clear_cuda_cache(logger)
    logger.info("Loading CLIP model")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return clip_model, clip_processor

def get_clip_similarity(image, caption, clip_model, clip_processor, device, logger):
    clip_model = clip_model.to(device)
    inputs = clip_processor(text=[caption], images=image, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        image_features = clip_model.get_image_features(inputs["pixel_values"])
        text_features = clip_model.get_text_features(inputs["input_ids"])
    similarity = torch.cosine_similarity(image_features, text_features).item()
    clip_model = device_to_cpu(clip_model, logger)
    return similarity

# Load captions (Updated to handle both list and dict JSON formats)
def load_captions(dataset_paths, logger):
    image_id_to_caption = {}
    def is_valid_caption(caption):
        if not isinstance(caption, str):
            return False
        if sum(c.isdigit() for c in caption) > 5 or re.search(r"[^a-zA-Z0-9\s,.!?']", caption) or \
           len(set(caption.split())) < len(caption.split()) * 0.6:
            return False
        return True

    for dataset_path in dataset_paths:
        json_path = os.path.join(dataset_path, "captions.json")
        if not os.path.exists(json_path):
            logger.warning(f"Captions file not found at {json_path}")
            continue
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for image_name, caption in data.items():
                    image_name_npy = image_name.replace(".jpg", ".npy")
                    if is_valid_caption(caption):
                        image_id_to_caption[image_name_npy] = caption
            elif isinstance(data, list):
                for item in data:
                    image_name = item.get("image", "")
                    captions = item.get("captions", [])
                    image_name_npy = image_name.replace(".jpg", ".npy")
                    valid_captions = [cap for cap in captions if is_valid_caption(cap)]
                    if valid_captions:
                        image_id_to_caption[image_name_npy] = valid_captions[0]
            logger.info(f"Loaded {len(image_id_to_caption)} captions from {json_path}")
        except Exception as e:
            logger.error(f"Error loading captions from {json_path}: {e}")
    return image_id_to_caption

# Custom Dataset
class CustomDataset(Dataset):
    def __init__(self, image_folders, captions_dict, transform=None, clip_threshold=0.25, 
                 clip_model=None, clip_processor=None, device=None, logger=None):
        self.image_folders = image_folders
        self.captions_dict = captions_dict
        self.image_files = []
        self.transform = transform if transform else transforms.ToTensor()
        self.clip_threshold = clip_threshold
        self.clip_model = clip_model
        self.clip_processor = clip_processor
        self.device = device
        self.logger = logger

        for folder in image_folders:
            if os.path.exists(folder):
                image_files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".npy")]
                self.image_files.extend(image_files)
                if self.logger:
                    self.logger.info(f"Found {len(image_files)} .npy images in {folder}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = self.image_files[idx]
        image_filename = os.path.basename(image_path)
        try:
            image_array = np.load(image_path)
            image = Image.fromarray((image_array * 255).astype(np.uint8)).convert("RGB")
            if image.size != (512, 512):
                image = image.resize((512, 512))
        except Exception as e:
            if self.logger:
                self.logger.error(f"Error loading image {image_path}: {e}")
            image = Image.new("RGB", (512, 512), color=0)
            return self.transform(image).to(torch.float16), "An image.", image_filename
            
        image = self.transform(image).to(torch.float16)  # Convert to float16
        caption = self.captions_dict.get(image_filename, "An image.")
        return image, caption, image_filename

# Batch caption processing
def batch_process_captions(dataset, clip_model, clip_processor, device, logger, clip_threshold=0.25, batch_size=4):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    processed_captions = {}
    clip_model = clip_model.to(device)
    
    for batch_images, batch_captions, batch_filenames in dataloader:
        batch_images = batch_images.to(device)
        for i, (image, caption, filename) in enumerate(zip(batch_images, batch_captions, batch_filenames)):
            try:
                denormalized_image = ((image + 1) / 2).clamp(0, 1)
                similarity = get_clip_similarity(denormalized_image.unsqueeze(0), caption, clip_model, clip_processor, device, logger)
                processed_captions[filename] = caption
            except Exception as e:
                logger.error(f"Error processing caption for {filename}: {e}")
                processed_captions[filename] = caption
        clear_cuda_cache(logger)
    clip_model = device_to_cpu(clip_model, logger)
    return processed_captions

# Hyperparameter configs
def get_hyperparameter_configs(fast_mode=True):
    if fast_mode:
        return [{
            'learning_rate': 2e-5, 'lora_rank': 16, 'lora_alpha': 32, 'lora_dropout': 0.1,
            'ema_beta': 0.999, 'clip_threshold': 0.25, 'batch_size': 1
        }]
    else:
        configs = []
        learning_rates = [1e-5, 2e-5]
        lora_ranks = [8, 16]
        for lr in learning_rates:
            for rank in lora_ranks:
                configs.append({
                    'learning_rate': lr, 'lora_rank': rank, 'lora_alpha': 32, 'lora_dropout': 0.1,
                    'ema_beta': 0.999, 'clip_threshold': 0.25, 'batch_size': 1
                })
        return configs

# Validation loop
def validate(model, val_loader, text_encoder, tokenizer, vae, device, perceptual_loss_fn, structural_loss_fn, logger):
    model.eval()
    val_loss = perceptual_total = structural_total = 0.0
    with torch.no_grad():
        for batch_data in val_loader:
            try:
                images, captions = batch_data[0].to(device), batch_data[1]
                latents = vae.encode(images).latent_dist.sample() * 0.18215
                timesteps = torch.randint(0, 1000, (images.shape[0],), device=device).long()
                tokens = tokenizer(captions, padding=True, truncation=True, return_tensors="pt").to(device)
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    encoder_hidden_states = text_encoder(tokens.input_ids)[0]
                    noise_pred = model(latents, timesteps, encoder_hidden_states).sample
                    loss = F.mse_loss(noise_pred, latents)
                generated_images = vae.decode(latents).sample
                perceptual_score = perceptual_loss_fn(generated_images, images).mean().item()
                structural_score = structural_loss_fn(generated_images, images).mean().item()
                val_loss += loss.item()
                perceptual_total += perceptual_score
                structural_total += structural_score
            except Exception as e:
                logger.error(f"Validation error: {e}")
                continue
    return (val_loss / len(val_loader) if val_loader else 0,
            perceptual_total / len(val_loader) if val_loader else 0,
            structural_total / len(val_loader) if val_loader else 0)

# Main training function
def train_with_hyperparameter_tuning(fast_mode=True):
    logger = setup_logging()
    
    ensure_directory(output_base_dir)
    ensure_directory(models_dir)
    ensure_directory(results_dir)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    if device.type != "cuda":
        logger.error("CUDA not available. Training will be slow on CPU.")
        return

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    base_model = "stabilityai/stable-diffusion-2-1"

    perceptual_loss_fn = LPIPS(net='vgg').to(device) if LPIPS_AVAILABLE else simple_perceptual_loss
    structural_loss_fn = ssim if SSIM_AVAILABLE else calculate_psnr
    perceptual_metric_name = "LPIPS" if LPIPS_AVAILABLE else "Simple Perceptual Loss"
    structural_metric_name = "SSIM" if SSIM_AVAILABLE else "PSNR"

    logger.info(f"Using {perceptual_metric_name} for perceptual quality")
    logger.info(f"Using {structural_metric_name} for structural similarity")

    logger.info("Loading CLIP model")
    clip_model, clip_processor = setup_clip_model(device, logger)
    image_id_to_caption = load_captions(dataset_paths, logger)
    configs = get_hyperparameter_configs(fast_mode)
    results = {}

    for config_idx, config in enumerate(configs):
        logger.info(f"Setting up configuration {config_idx+1}/{len(configs)}: {config}")
        
        clear_cuda_cache(logger)
        base_dataset = CustomDataset(
            dataset_paths, image_id_to_caption,
            transform=transforms.Compose([
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomCrop((512, 512)), 
                transforms.ToTensor(),
            ]),
            clip_threshold=config['clip_threshold'], clip_model=clip_model, clip_processor=clip_processor,
            device=device, logger=logger
        )

        if fast_mode:
            subset_size = min(100, len(base_dataset))
            subset_indices = torch.randperm(len(base_dataset))[:subset_size].tolist()
            base_subset = torch.utils.data.Subset(base_dataset, subset_indices)
            processed_captions = batch_process_captions(
                base_subset, clip_model, clip_processor, device, logger, config['clip_threshold'], batch_size=4
            )
            for filename, caption in processed_captions.items():
                image_id_to_caption[filename] = caption

        dataset = CustomDataset(dataset_paths, image_id_to_caption, transform=base_dataset.transform,
                               clip_threshold=config['clip_threshold'], logger=logger)
        dataset_size = min(200, len(dataset)) if fast_mode else len(dataset)
        subset_indices = torch.randperm(len(dataset))[:dataset_size].tolist()
        dataset = torch.utils.data.Subset(dataset, subset_indices)
        train_size = int(0.9 * len(dataset))
        train_dataset, val_dataset = random_split(dataset, [train_size, len(dataset) - train_size])

        train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True,#####batch_size=config['batch_size']
                                 num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False,
                               num_workers=0, pin_memory=True)

        logger.info(f"Memory before loading pipeline: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        clear_cuda_cache(logger)
        logger.info("Loading Stable Diffusion pipeline")
        try:
            pipeline = StableDiffusionPipeline.from_pretrained(base_model, torch_dtype=torch.float16,
                                                              use_safetensors=True, low_cpu_mem_usage=True)
            unet, tokenizer, text_encoder, vae = pipeline.unet, pipeline.tokenizer, pipeline.text_encoder, pipeline.vae
            scheduler = pipeline.scheduler
            logger.info("Pipeline loaded successfully")
            del pipeline
            clear_cuda_cache(logger)
        except Exception as e:
            logger.error(f"Failed to load Stable Diffusion pipeline: {e}")
            sys.exit(1)

        vae = vae.to(device)
        text_encoder = text_encoder.to(device)

        logger.info("Configuring LoRA for UNet")
        lora_config = LoraConfig(
            r=8,######### r=config['lora_rank'] 
            lora_alpha=8,#lora_alpha=config['lora_alpha']
            lora_dropout=0.1,# lora_dropout=config['lora_dropout']
            target_modules=["to_k", "to_q", "to_v", "to_out.0"]
        )
        try:
            unet = get_peft_model(unet, lora_config).to(device)
            logger.info("LoRA applied to UNet successfully")
        except Exception as e:
            logger.error(f"Failed to apply LoRA to UNet: {e}")
            sys.exit(1)

        optimizer = AdamW(unet.parameters(), lr=1e-5, weight_decay=0.01)##################################optimizer = AdamW(unet.parameters(), lr=config['learning_rate'], weight_decay=0.01)
        ema = EMA(unet, beta=config['ema_beta'])

        best_val_loss = float('inf')
        best_val_perceptual = 0.0  # Initialize to avoid unbound variable
        best_val_structural = 0.0  # Initialize to avoid unbound variable
        num_epochs = 5

        for epoch in range(num_epochs):
            unet.train()
            epoch_loss = batch_count = 0
            start_time = time.time()

            logger.info(f"Starting epoch {epoch + 1}")
            for batch_data in train_loader:
                try:
                    images, captions = batch_data[0].to(device), batch_data[1]
                    with torch.no_grad():
                        latents = vae.encode(images).latent_dist.sample() * 0.18215
                        noise = torch.randn_like(latents)
                        timesteps = torch.randint(0, scheduler.config.num_train_timesteps, 
                                                (images.shape[0],), device=device).long()
                        noisy_latents = scheduler.add_noise(latents, noise, timesteps)
                    tokens = tokenizer(captions, padding=True, truncation=True, return_tensors="pt").to(device)
                    optimizer.zero_grad()
                    with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                        encoder_hidden_states = text_encoder(tokens.input_ids)[0]
                        noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
                        mse_loss = F.mse_loss(noise_pred, noise)
                        hinge_loss = torch.clamp(1 - torch.norm(noise_pred - noise, p=2), min=0).mean()
                        loss = mse_loss + 0.1 * hinge_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                    optimizer.step()
                    ema.update()
                    epoch_loss += loss.item()
                    batch_count += 1
                    if batch_count % 5 == 0:
                        logger.info(f"[Config {config_idx+1}] Epoch {epoch + 1}, Batch {batch_count}, Loss: {loss.item():.6f}")
                        clear_cuda_cache(logger)
                except Exception as e:
                    logger.error(f"Training error in batch: {e}")
                    continue

            if batch_count > 0:
                val_loss, val_perceptual, val_structural = validate(
                    unet, val_loader, text_encoder, tokenizer, vae, device, perceptual_loss_fn, 
                    structural_loss_fn, logger
                )
                avg_loss = epoch_loss / batch_count
                epoch_time = time.time() - start_time
                logger.info(f"[Config {config_idx+1}] Epoch {epoch + 1} - Train Loss: {avg_loss:.6f}, "
                            f"Val Loss: {val_loss:.6f}, {perceptual_metric_name}: {val_perceptual:.6f}, "
                            f"{structural_metric_name}: {val_structural:.6f}, Time: {epoch_time:.2f}s")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_val_perceptual = val_perceptual
                    best_val_structural = val_structural
                    config_save_path = os.path.join(models_dir, f"lora_finetuned_config_{config_idx}")
                    ensure_empty_directory(config_save_path)
                    os.makedirs(os.path.join(config_save_path, "unet"), exist_ok=True)
                    
                    unet.save_pretrained(os.path.join(config_save_path, "unet"))
                    
                    metrics_data = {**config, "val_loss": best_val_loss,
                                   f"{perceptual_metric_name.lower().replace(' ', '_')}": best_val_perceptual,
                                   f"{structural_metric_name.lower().replace(' ', '_')}": best_val_structural}
                    with open(os.path.join(config_save_path, "config.json"), "w") as f:
                        json.dump(metrics_data, f, indent=2)

        results[config_idx] = {**config, "best_val_loss": best_val_loss,
                              f"{perceptual_metric_name.lower().replace(' ', '_')}": best_val_perceptual,
                              f"{structural_metric_name.lower().replace(' ', '_')}": best_val_structural}
        with open(os.path.join(results_dir, "hyperparameter_results.json"), "w") as f:
            json.dump(results, f, indent=2)

        del unet, text_encoder, vae, ema, optimizer, scheduler
        clear_cuda_cache(logger)

    if results:
        best_config_idx = min(results.keys(), key=lambda k: results[k]["best_val_loss"])
        best_config = results[best_config_idx]
        logger.info(f"Best configuration: {best_config}")
        best_model_path = os.path.join(models_dir, f"lora_finetuned_config_{best_config_idx}")
        final_path = os.path.join(models_dir, "lora_finetuned")######
        ensure_empty_directory(final_path)############
        for item in os.listdir(best_model_path):
            s, d = os.path.join(best_model_path, item), os.path.join(final_path, item)
            if os.path.isdir(s):
                shutil.copytree(s, d)
            else:
                shutil.copy2(s, d)
        logger.info(f"Best model saved to {final_path}")

if __name__ == "__main__":
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    FAST_MODE = True
    
    if torch.cuda.is_available():
        print(f"Running on GPU: {torch.cuda.get_device_name(0)}")
        try:
            train_with_hyperparameter_tuning(FAST_MODE)
        except Exception as e:
            print(f"Main process error: {e}")
            sys.exit(1)
    else:
        print("No CUDA devices detected. Running on CPU is not supported.")