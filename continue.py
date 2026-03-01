import os
import sys
import torch
import torchaudio
from audiocraft.models import MusicGen
from audiocraft.data.audio import audio_write

def continue_audio(reference_filename, prompt, model_name='facebook/musicgen-small'):
    # Search in root and exports/
    possible_paths = [
        reference_filename,
        os.path.join("exports", reference_filename)
    ]
    
    ref_path = None
    for path in possible_paths:
        if os.path.exists(path):
            ref_path = path
            break
            
    if not ref_path:
        print(f"ERROR: Reference file {reference_filename} not found.")
        sys.exit(1)

    print(f"--- Loading Reference: {ref_path} ---")
    prompt_waveform, prompt_sr = torchaudio.load(ref_path)
    
    # Audiocraft MusicGen has a 30s window. 
    # If the file is long, we take the last 5 seconds to prompt the next part.
    max_prompt_duration = 5 
    num_samples = prompt_waveform.shape[-1]
    max_samples = max_prompt_duration * prompt_sr
    
    if num_samples > max_samples:
        print(f"--- Trimming prompt to last {max_prompt_duration}s for continuity ---")
        prompt_waveform = prompt_waveform[..., -max_samples:]

    print(f"--- Initializing Model on CUDA ---")
    model = MusicGen.get_pretrained(model_name)
    model.set_generation_params(duration=15) # Generate 15 additional seconds

    print(f"--- Generating Continuation: {prompt} ---")
    output = model.generate_continuation(
        prompt_waveform, 
        prompt_sample_rate=prompt_sr, 
        descriptions=[prompt], 
        progress=True
    )

    # Filename cleanup
    timestamp = reference_filename.split('_')[1] if '_' in reference_filename else "cont"
    clean_prompt = prompt.replace(" ", "_")[:30]
    out_filename = f"cont_{timestamp}_{clean_prompt}"
    out_path = os.path.join("exports", out_filename)

    audio_write(
        out_path, 
        output[0].cpu(), 
        model.sample_rate, 
        strategy="loudness", 
        loudness_compressor=True
    )
    print(f"DONE: {out_path}.wav")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: uv run python continue.py <reference_wav> <prompt>")
        sys.exit(1)
    
    continue_audio(sys.argv[1], sys.argv[2])