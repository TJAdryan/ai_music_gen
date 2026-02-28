import torch
import scipy.io.wavfile
from audiocraft.models import MusicGen
from pathlib import Path
import sys
from datetime import datetime
import re

def sanitize_filename(text):
    return re.sub(r'(?u)[^-\w.]', '_', text)[:50]

def run_ai_generation(prompt: str, seconds: int = 30):
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Setup Paths
        project_root = Path.cwd()
        export_dir = project_root / "exports"
        export_dir.mkdir(exist_ok=True)

        print(f"--- Initializing Model on {device.upper()} ---")
        
        # Correct API: Pass device directly to get_pretrained
        model = MusicGen.get_pretrained('facebook/musicgen-medium', device=device)
        model.set_generation_params(duration=seconds)

        print(f"Processing: {prompt}")
        wav = model.generate([prompt], progress=True)
        
        # Move tensor to CPU for saving
        audio_data = wav[0].cpu().numpy()
        
        # Unique Naming
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prompt_slug = sanitize_filename(prompt)
        filename = f"gen_{timestamp}_{prompt_slug}.wav"
        output_path = export_dir / filename
        
        scipy.io.wavfile.write(output_path, model.sample_rate, audio_data[0])
        print(f"DONE: {output_path}")

    except Exception as e:
        print(f"ERROR: Generation failed. Details: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run python generate.py \"your prompt\"")
        sys.exit(1)
        
    run_ai_generation(sys.argv[1])