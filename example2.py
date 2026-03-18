import torch
from diffusers import StableDiffusionPipeline, EulerDiscreteScheduler, UNet2DConditionModel
from peft import PeftModel
import os
import speech_recognition as sr

# Paths
base_model = "stabilityai/stable-diffusion-2-1"
finetuned_model_path = r"D:\Users\Rushank\Amrita\Amrita\SEM_6\NNDL\Hackathon\outputs\models\lora_finetuned\unet"
output_dir = r"D:\Users\Rushank\Amrita\Amrita\SEM_6\NNDL\Hackathon\outputs\generated_images"

# Ensure output directory exists
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

def load_finetuned_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for efficient image generation.")

    print(f"Running on {device}: {torch.cuda.get_device_name(0)}")

    # Load the base pipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        use_safetensors=True
    )

    # Load the base UNet
    unet = pipe.unet

    # Check if the fine-tuned LoRA model exists
    if not os.path.exists(finetuned_model_path):
        raise FileNotFoundError(f"Fine-tuned model not found at {finetuned_model_path}")

    # Load the LoRA weights using peft
    try:
        finetuned_unet = PeftModel.from_pretrained(unet, finetuned_model_path, torch_dtype=torch.float16)
    except Exception as e:
        raise RuntimeError(f"Failed to load LoRA weights: {e}")

    # Replace the pipeline's UNet with the fine-tuned version
    pipe.unet = finetuned_unet.to(device)

    # Use Euler scheduler for faster inference
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)

    # Move pipeline to GPU
    pipe = pipe.to(device)

    return pipe

def generate_image(pipe, prompt, output_path, num_inference_steps=50, guidance_scale=7.5):
    with torch.no_grad():
        image = pipe(
            prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale
        ).images[0]
    image.save(output_path)
    print(f"Image saved to {output_path}")
    return image

def get_speech_input():
    # Initialize recognizer
    recognizer = sr.Recognizer()
    
    # Use microphone as source
    with sr.Microphone() as source:
        print("Please speak your prompt (you have 5 seconds)...")
        # Adjust for ambient noise
        recognizer.adjust_for_ambient_noise(source, duration=1)
        try:
            # Listen for 5 seconds
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
            # Convert speech to text
            prompt = recognizer.recognize_google(audio)
            print(f"You said: {prompt}")
            return prompt
        except sr.WaitTimeoutError:
            print("No speech detected within 5 seconds")
            return None
        except sr.UnknownValueError:
            print("Could not understand the audio")
            return None
        except sr.RequestError as e:
            print(f"Could not request results; {e}")
            return None

def main():
    try:
        pipe = load_finetuned_model()
        # Get prompt from speech
        prompt = get_speech_input()
        
        if prompt is None:
            print("Falling back to text input due to speech recognition failure")
            prompt = input("Enter a text prompt for image generation (e.g., 'A beautiful sunset'): ")
        
        sanitized_prompt = "".join(c if c.isalnum() else "_" for c in prompt[:50])
        output_path = os.path.join(output_dir, f"generated_{sanitized_prompt}.png")
        generate_image(pipe, prompt, output_path)
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()