import os
import sys
import torch
import torchaudio as ta
from pathlib import Path

def main():
    print("=== Chatterbox Voice Setup ===")
    print("This script will help you copy a voice from a local reference audio file.")
    print("The reference file should be a clean, clear recording of a single speaker.")
    print("Recommended length is 5-10 seconds.")
    print("-" * 30)

    # Prompt for audio file
    while True:
        ref_path = input("Enter the absolute path to your reference audio file (e.g., .wav or .mp3): ").strip()
        
        # Remove quotes if dragged and dropped in terminal
        if ref_path.startswith('"') and ref_path.endswith('"'):
            ref_path = ref_path[1:-1]
        
        if not ref_path:
            print("Path cannot be empty. Please try again.")
            continue
            
        if not os.path.exists(ref_path):
            print(f"Error: File not found at '{ref_path}'. Please check the path and try again.")
            continue
            
        break

    print(f"\nUsing reference file: {ref_path}")
    print("Loading Chatterbox Original model. This might take a moment...")
    
    try:
        from chatterbox.tts import ChatterboxTTS
    except ImportError as e:
        print(f"Error importing chatterbox-tts: {e}")
        print("Please ensure all dependencies are installed.")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    try:
        # Load the Chatterbox Original model
        model = ChatterboxTTS.from_pretrained(device=device)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    print("\nModel loaded successfully!")
    print("Generating a test sample with your custom voice...")
    
    test_text = "Hello! This is a test of your custom voice using the Chatterbox text-to-speech model. I hope it sounds great!"
    
    try:
        wav_cloned = model.generate(test_text, audio_prompt_path=ref_path)
        output_path = "voice_test_sample.wav"
        import soundfile as sf
        sf.write(output_path, wav_cloned.squeeze().cpu().numpy(), model.sr)
        print(f"\nSuccess! Test sample saved to: {os.path.abspath(output_path)}")
        print("Please listen to 'voice_test_sample.wav' to verify the voice quality.")
        print("If you are satisfied, you can use this reference file for the audiobook generator.")
    except Exception as e:
        print(f"Error generating audio: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
