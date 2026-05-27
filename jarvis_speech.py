import os
import sys
import numpy as np
import soundfile as sf

# Import local packages
try:
    from kokoro_onnx import Kokoro
except ImportError:
    print("[ERREUR] kokoro-onnx n'est pas installé. Lancez d'abord setup_project.py.")
    sys.exit(1)

def shift_pitch_and_speed(samples, target_rate, original_rate, pitch_factor=0.85):
    """
    DSP Trick: Lower the pitch of the audio using numpy interpolation.
    pitch_factor < 1.0 deepens the voice.
    We compensate the speed stretching in the generator parameters.
    """
    if pitch_factor == 1.0:
        return samples
    
    # Resample audio using linear interpolation
    num_samples = len(samples)
    new_num_samples = int(num_samples / pitch_factor)
    
    old_indices = np.arange(num_samples)
    new_indices = np.linspace(0, num_samples - 1, new_num_samples)
    
    resampled_samples = np.interp(new_indices, old_indices, samples)
    return resampled_samples

def apply_librosa_effects(samples, sample_rate, pitch_factor=1.15, rate_factor=2.0):
    """
    State-of-the-art vocal post-processing using librosa.
    pitch_factor: factor of frequency shifting (e.g. 1.15 = 15% higher, 0.65 = 35% lower).
    rate_factor: speaking rate speed factor (e.g. 2.0 = twice as fast, 1.0 = normal).
    """
    try:
        import librosa
        
        y = samples.astype(np.float32)
        
        # 1. Apply time stretch (change speed without shifting pitch)
        if rate_factor != 1.0:
            print(f"[DSP J.A.R.V.I.S.] Étirement temporel Librosa (Vitesse: {rate_factor}x)...")
            y = librosa.effects.time_stretch(y, rate=rate_factor)
            
        # 2. Apply pitch shift (change pitch without shifting speed)
        if pitch_factor != 1.0:
            # Convert frequency ratio to steps: steps = 12 * log2(pitch_factor)
            n_steps = 12.0 * np.log2(pitch_factor)
            print(f"[DSP J.A.R.V.I.S.] Décalage de hauteur Librosa (Pitch factor: {pitch_factor} -> Demi-tons: {n_steps:+.2f})...")
            y = librosa.effects.pitch_shift(y, sr=sample_rate, n_steps=n_steps)
            
        return y
    except Exception as e:
        print(f"[Alerte DSP] Échec des effets Librosa ({e}). Utilisation du repli linéaire...")
        # Fall back to standard shift_pitch_and_speed
        return shift_pitch_and_speed(samples, rate_factor, sample_rate, pitch_factor=pitch_factor)

def generate_jarvis_speech(text, output_path="output.wav", model_type="kokoro", pitch=1.15, rate=2.0, voice="bm_george"):
    """
    Generates high quality offline voice cloning.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")
    
    # If explicit 'piper' voice is requested, change model type
    if voice == "piper":
        model_type = "piper"
        
    if model_type == "kokoro":
        model_path = os.path.join(models_dir, "kokoro-v1.0.onnx")
        voices_path = os.path.join(models_dir, "voices-v1.0.bin")
        
        if not os.path.exists(model_path) or not os.path.exists(voices_path):
            raise FileNotFoundError("Les fichiers du modèle Kokoro sont introuvables. Lancez setup_project.py.")
            
        print(f"[J.A.R.V.I.S.] Chargement du modèle Kokoro...")
        kokoro = Kokoro(model_path, voices_path)
        
        # Determine Kokoro voice (fallback to bm_george if 'piper' was passed but kokoro selected)
        voice_style = voice if voice != "piper" else "bm_george"
        
        # Compensation: if pitch_factor is 0.85 (which stretches and slows audio), 
        # we generate the text faster (e.g. speed = 1.15) so the final resampled audio has a standard pacing of ~0.9x.
        # With the user's pitch=1.15, we adjust the baseline generation speed parameter accordingly.
        speed_param = 1.15 if pitch < 1.0 else 1.0
        
        print(f"[J.A.R.V.I.S.] Synthèse vocale de : '{text}' avec la voix : {voice_style}")
        samples, sample_rate = kokoro.create(
            text,
            voice=voice_style,
            speed=speed_param,
            trim=True
        )
        
        # Apply our custom DSP pitch deepening
        print(f"[J.A.R.V.I.S.] Application des filtres vocaux (Pitch: {pitch}, Rate: {rate})...")
        processed_samples = shift_pitch_and_speed(samples, rate, sample_rate, pitch_factor=pitch)
        
        # Save output
        sf.write(output_path, processed_samples, sample_rate)
        print(f"[J.A.R.V.I.S.] Fichier audio généré avec succès dans : {output_path}")
        return output_path
        
    elif model_type == "xtts":
        print(f"[J.A.R.V.I.S.] Synthèse vocale par clonage XTTS v2...")
        try:
            from jarvis_clone import generate_cloned_speech
            # Determine language: if voice is xtts_fr or french, use 'fr', else default to 'en'
            lang = "fr" if (voice == "xtts_fr" or voice == "ff_siwis") else "en"
            generate_cloned_speech(
                text=text,
                output_path=output_path,
                language=lang,
                speaker_wav="jarvis_ref.wav"
            )
            
            # Post-process with high-fidelity Librosa effects (Pitch and Rate)
            if pitch != 1.0 or rate != 1.0:
                print(f"[J.A.R.V.I.S.] Application des filtres vocaux Librosa sur le clonage XTTS (Pitch: {pitch}, Rate: {rate})...")
                samples, sample_rate = sf.read(output_path)
                processed_samples = apply_librosa_effects(samples, sample_rate, pitch_factor=pitch, rate_factor=rate)
                sf.write(output_path, processed_samples, sample_rate)
                
            return output_path
        except Exception as e:
            print(f"[Alerte] Échec de la synthèse par clonage XTTS : {e}. Bascule sur Kokoro J.A.R.V.I.S.")
            # Fall back to kokoro engine
            return generate_jarvis_speech(text, output_path, "kokoro", pitch, rate, voice)
            
    elif model_type == "piper":
        # Piper Jarvis ONNX model setup
        # Piper uses phone phonemizers. If running via terminal binary, it's extremely solid.
        # We can implement a subprocess call to piper if installed, otherwise fallback to Kokoro.
        piper_binary = os.path.join(base_dir, "piper") # or search in PATH
        piper_model = os.path.join(models_dir, "en_GB-jarvis-medium.onnx")
        
        if os.path.exists(piper_model):
            # We can check if we can run piper using python `piper` package or falling back to Kokoro.
            # If piper package is installed:
            try:
                import subprocess
                # We can call piper executable if it exists, or run it through python piper module
                print(f"[J.A.R.V.I.S.] Utilisation du modèle Piper en_GB-jarvis-medium...")
                
                # Check if we have standard piper executable
                cmd = f"echo '{text}' | piper --model {piper_model} --output_file {output_path}"
                # Let's try to run the CLI directly if available
                subprocess.run(cmd, shell=True, check=True)
                print(f"[J.A.R.V.I.S.] Synthèse Piper terminée dans : {output_path}")
                return output_path
            except Exception as e:
                print(f"[Alerte] Erreur lors de l'appel de Piper CLI : {e}. Bascule sur Kokoro J.A.R.V.I.S.")
                return generate_jarvis_speech(text, output_path, "kokoro", pitch, rate)
        else:
            print("[Alerte] Modèle Piper introuvable. Bascule automatique sur Kokoro.")
            return generate_jarvis_speech(text, output_path, "kokoro", pitch, rate)
            
    else:
        raise ValueError(f"Type de modèle inconnu : {model_type}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        text_arg = sys.argv[1]
    else:
        text_arg = "At your service, sir. All local systems are operating at peak performance."
        
    out_file = "jarvis_test.wav"
    generate_jarvis_speech(text_arg, out_file)
    print(f"Test complété. Fichier de sortie : {out_file}")
