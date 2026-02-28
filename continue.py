import torch
import scipy.io.wavfile
import torchaudio
from audiocraft.models import MusicGen
from pathlib import Path
import sys
from datetime import datetime
import re

def sanitize(text):
    return re.sub(r'(?u)[^-\w.]', '_', text)[:50]

def run_continuation(input_file: str, prompt: str):
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Setup Arrangement Folder
        output_dir = Path.cwd() / "exports" / "arrangements"
        output_dir.mkdir(parents=True, exist_ok=True)

        input_path = Path(input_file)
        if not input_path.exists():
            print(f"ERROR: Reference file {input_file} not found.")
            return

        print(f"--- Loading Reference: {input_path.name} ---")
        melody, sr = torchaudio.load(input_path)
        
        # Take the last 10 seconds to inform the transition
        melody_segment = melody[..., -int(sr * 10):]

        model = MusicGen.get_pretrained('facebook/musicgen-medium', device=device)
        model.set_generation_params(duration=30)

        print(f"Generating continuation: {prompt}")
        wav = model.generate_continuation(melody_segment, sr, [prompt], progress=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"cont_{timestamp}_{sanitize(prompt)}.wav"
        output_path = output_dir / filename
        
        scipy.io.wavfile.write(output_path, model.sample_rate, wav[0].cpu().numpy()[0])
        print(f"DONE: Saved to {output_path}")

    except Exception as e:
        print(f"ERROR: {str(e)}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: uv run python continue.py <input_file> \"prompt\"")
        sys.exit(1)
    run_continuation(sys.argv[1], sys.argv[2])