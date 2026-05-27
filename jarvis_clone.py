import os
# Auto-agree to the Coqui TTS non-commercial license agreement (CPML)
os.environ["COQUI_TOS_AGREED"] = "1"

import sys
import time

# Lazy loading to avoid slow startup when importing in server.py
_tts_instance = None

def get_tts_model():
    global _tts_instance
    if _tts_instance is not None:
        return _tts_instance
        
    try:
        import torch
        from TTS.api import TTS
    except ImportError as e:
        print(f"[ERREUR] Les dépendances de clonage (torch, coqui-tts) ne sont pas installées : {e}")
        raise e
        
    # Check for MPS (Metal Performance Shaders) on Apple Silicon M1
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[J.A.R.V.I.S. Clonage] Chargement du modèle XTTS v2 sur : {device}...")
    
    start_time = time.time()
    try:
        # Load XTTS v2. It will download the weights if not present (~1.8 GB)
        _tts_instance = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
        print(f"[J.A.R.V.I.S. Clonage] Modèle chargé avec succès sur {device} en {time.time() - start_time:.2f}s !")
    except Exception as e:
        print(f"[Alerte] Erreur lors du chargement sur {device} : {e}. Tentative de repli sur CPU...")
        try:
            start_cpu_time = time.time()
            _tts_instance = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
            print(f"[J.A.R.V.I.S. Clonage] Modèle chargé avec succès sur CPU en {time.time() - start_cpu_time:.2f}s !")
        except Exception as cpu_err:
            print(f"[ERREUR] Impossible de charger le modèle sur CPU : {cpu_err}")
            raise cpu_err
            
    return _tts_instance

def generate_cloned_speech(text, output_path, language="en", speaker_wav="jarvis_ref.wav"):
    """
    Synthesize speech using zero-shot cloning with XTTS v2.
    text: Text to synthesize.
    output_path: Path to save the wav file.
    language: 'en' for English, 'fr' for French.
    speaker_wav: Path to the reference voice wav.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ref_path = os.path.join(base_dir, speaker_wav)
    
    if not os.path.exists(ref_path):
        raise FileNotFoundError(f"Fichier de référence vocale introuvable : {ref_path}")
        
    # Get or initialize the TTS model instance
    tts = get_tts_model()
    
    print(f"[J.A.R.V.I.S. Clonage] Synthèse clonée lancée...")
    print(f" - Langue : {language}")
    print(f" - Texte : '{text}'")
    print(f" - Référence : {speaker_wav}")
    
    start_time = time.time()
    try:
        # Generate cloned audio
        tts.tts_to_file(
            text=text,
            speaker_wav=ref_path,
            language=language,
            file_path=output_path
        )
        print(f"[J.A.R.V.I.S. Clonage] Synthèse terminée avec succès en {time.time() - start_time:.2f}s ! Sortie : {output_path}")
        return output_path
    except Exception as e:
        print(f"[Alerte] Échec de la synthèse XTTS : {e}")
        # If we failed on MPS, we try a fallback where we re-load on CPU
        device = getattr(tts, 'device', 'cpu')
        if "mps" in str(device) or "cuda" in str(device):
            print("[J.A.R.V.I.S. Clonage] Tentative de bascule de secours sur CPU pour cette synthèse...")
            try:
                # Move TTS model to CPU
                tts.to("cpu")
                tts.tts_to_file(
                    text=text,
                    speaker_wav=ref_path,
                    language=language,
                    file_path=output_path
                )
                print(f"[J.A.R.V.I.S. Clonage] Synthèse de secours CPU réussie en {time.time() - start_time:.2f}s !")
                return output_path
            except Exception as cpu_err:
                print(f"[ERREUR] Échec de la synthèse de secours sur CPU : {cpu_err}")
                raise cpu_err
        else:
            raise e

if __name__ == "__main__":
    test_text = "At your service, sir. Zero shot voice cloning system is now online."
    out = "jarvis_cloned_test.wav"
    print("Test autonome du clonage vocal...")
    try:
        generate_cloned_speech(test_text, out, language="en")
        print(f"Fichier de test généré : {out}")
    except Exception as err:
        print(f"Erreur de test : {err}")
