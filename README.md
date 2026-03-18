# AuralVision 🎤→🖼️
### From Voice to Visuals — AI Image Generation with Speech Input

Built for a hackathon (Team_18), AuralVision lets you generate images by just *talking*. Speak a prompt, and it converts your voice to a high-quality image using a LoRA fine-tuned Stable Diffusion model. You can also type if you prefer.

---

## What's in this repo

| File | What it does |
|---|---|
| `ai_image_generator.py` | Main GUI app (Tkinter) — this is what you run |
| `example2.py` | Model loading + image generation logic |
| `J_son.py` | Training script — fine-tunes SD 2.1 with LoRA |
| `download.py` | Downloads images from the `text-to-image-2M` dataset |
| `link.py` | Maps COCO images to their captions from annotation JSONs |
| `preprocess.py` | Resizes images, normalizes them, cleans up captions |

---

## How it works

1. **Dataset** — Images + captions pulled from HuggingFace (`jackyhate/text-to-image-2M`) or COCO
2. **Preprocessing** — Images resized to 256×256, captions lowercased and cleaned
3. **Training** — Stable Diffusion 2.1 UNet fine-tuned with LoRA using CLIP embeddings and a diffusion loss
4. **Inference** — The fine-tuned model runs on your GPU; prompts come from voice (Google Speech API) or text
5. **UI** — A desktop GUI built with Tkinter; includes generation history, dark mode, and PDF export

---

## Requirements

**Hardware:** CUDA-capable GPU (the inference script will throw if you're on CPU — this is intentional, SD 2.1 is too slow otherwise)

**Python:** 3.9+

Install dependencies:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install diffusers transformers peft accelerate
pip install SpeechRecognition pillow reportlab ema-pytorch
pip install datasets requests tqdm
```

Optional but recommended for training metrics:

```bash
pip install lpips pytorch-msssim
```

You'll also need a working microphone if you want the voice input feature.

---

## Running the app

**Step 1** — Make sure you have the fine-tuned LoRA weights. Update the path in `example2.py`:

```python
finetuned_model_path = r"path/to/your/lora_finetuned/unet"
```

**Step 2** — Launch the GUI:

```bash
python ai_image_generator.py
```

The app loads the model on startup (takes ~30–60 seconds depending on your GPU), then you're good to go.

To use voice input, click the 🎤 button and speak your prompt. You have 5 seconds. If speech fails, it falls back to the text box automatically.

---

## Training your own model

**1. Download the dataset**

```bash
python download.py
```

This grabs 1000 images by default from `jackyhate/text-to-image-2M`. Change `max_images` in the script if you want more.

If you're using COCO instead, run `link.py` to connect the images to their captions from the annotation JSONs.

**2. Preprocess**

```bash
python preprocess.py
```

Outputs `.npy` image arrays and a `captions.json` to your `preprocessed_data/` folder.

**3. Train**

```bash
python J_son.py
```

Update the paths at the top of the script before running. Training uses LoRA on the UNet with EMA, AdamW optimizer, and a mix of diffusion loss + optional perceptual loss (LPIPS if available, MSE fallback). Checkpoints save every N steps.

---

## Project structure (after setup)

```
AuralVision/
├── ai_image_generator.py
├── example2.py
├── J_son.py
├── download.py
├── link.py
├── preprocess.py
├── outputs/
│   ├── models/
│   │   └── lora_finetuned/unet/
│   └── generated_images/
└── preprocessed_data/
    ├── captions.json
    └── *.npy
```

---

## Known issues / things to be aware of

- The app **requires a CUDA GPU** — no CPU fallback for inference (by design, it's just too slow)
- Speech recognition uses Google's API, so you need an internet connection for that feature
- If the LoRA weights path is wrong, the app will show an error popup and run without the fine-tuned model
- Training logs go to `training.log` with rotation at 10MB

---

## Built with

- [Stable Diffusion 2.1](https://huggingface.co/stabilityai/stable-diffusion-2-1) — base model
- [PEFT / LoRA](https://github.com/huggingface/peft) — parameter-efficient fine-tuning
- [Diffusers](https://github.com/huggingface/diffusers) — SD pipeline
- [SpeechRecognition](https://github.com/Uberi/speech_recognition) — voice input
- Tkinter — GUI
