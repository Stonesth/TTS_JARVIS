import os
import sys
import subprocess
import urllib.request
import platform

# J.A.R.V.I.S. Sci-Fi terminal print utilities
def print_hud(text, color="cyan"):
    colors = {
        "cyan": "\033[96m",
        "green": "\033[92m",
        "yellow": "\033[93m",
        "red": "\033[91m",
        "bold": "\033[1m",
        "end": "\033[0m"
    }
    c_start = colors.get(color, colors["cyan"])
    c_end = colors["end"]
    print(f"{c_start}[J.A.R.V.I.S.] {text}{c_end}")

def download_file(url, destination):
    if os.path.exists(destination):
        print_hud(f"Le fichier '{os.path.basename(destination)}' existe déjà. Téléchargement ignoré.", "green")
        return True
    
    print_hud(f"Téléchargement de : {os.path.basename(destination)}...", "cyan")
    try:
        # Custom progress reporter for premium UX
        def progress_reporter(block_num, block_size, total_size):
            percent = min(100, int(block_num * block_size * 100 / total_size))
            sys.stdout.write(f"\r[J.A.R.V.I.S.] Progression : {percent}% [")
            bars = int(percent / 5)
            sys.stdout.write("=" * bars + " " * (20 - bars) + "]")
            sys.stdout.flush()

        urllib.request.urlretrieve(url, destination, progress_reporter)
        print("\n")
        print_hud(f"Téléchargement réussi : {os.path.basename(destination)} !", "green")
        return True
    except Exception as e:
        print(f"\n[ERREUR] Impossible de télécharger {url} : {e}")
        return False

def main():
    print_hud("=== INITIALISATION DU SYSTÈME VOCAL DE J.A.R.V.I.S. ===", "bold")
    print_hud(f"Détection de la plateforme : {platform.system()} ({platform.machine()})", "cyan")
    
    # 1. Create models directory
    models_dir = os.path.join(os.path.dirname(__file__), "models")
    os.makedirs(models_dir, exist_ok=True)
    print_hud(f"Dossier de cache des modèles configuré : {models_dir}", "green")

    # 2. Download Kokoro ONNX model and voices definition file
    kokoro_url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
    voices_url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
    
    print_hud("Téléchargement du modèle de synthèse haute fidélité Kokoro...", "cyan")
    download_file(kokoro_url, os.path.join(models_dir, "kokoro-v1.0.onnx"))
    download_file(voices_url, os.path.join(models_dir, "voices-v1.0.bin"))

    # 3. Download Piper J.A.R.V.I.S. model from Hugging Face (Corrected subdirectory paths)
    piper_jarvis_onnx = "https://huggingface.co/jgkawell/jarvis/resolve/main/en/en_GB/jarvis/medium/jarvis-medium.onnx"
    piper_jarvis_json = "https://huggingface.co/jgkawell/jarvis/resolve/main/en/en_GB/jarvis/medium/jarvis-medium.onnx.json"
    
    print_hud("Téléchargement du modèle de voix J.A.R.V.I.S. (Paul Bettany) depuis Hugging Face...", "cyan")
    download_file(piper_jarvis_onnx, os.path.join(models_dir, "en_GB-jarvis-medium.onnx"))
    download_file(piper_jarvis_json, os.path.join(models_dir, "en_GB-jarvis-medium.onnx.json"))

    # 4. Setup Python Virtual Environment and install packages
    print_hud("Initialisation de l'environnement virtuel Python (venv)...", "cyan")
    venv_dir = os.path.join(os.path.dirname(__file__), "venv")
    
    if not os.path.exists(venv_dir):
        try:
            subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
            print_hud("Environnement virtuel 'venv' créé avec succès.", "green")
        except Exception as e:
            print_hud(f"Erreur lors de la création du venv : {e}", "red")
            return
    else:
        print_hud("L'environnement virtuel 'venv' existe déjà.", "green")

    # Determine pip path inside venv
    if platform.system() == "Windows":
        pip_path = os.path.join(venv_dir, "Scripts", "pip")
    else:
        pip_path = os.path.join(venv_dir, "bin", "pip")

    print_hud("Installation des dépendances via pip. Veuillez patienter...", "cyan")
    try:
        # Upgrade pip first
        subprocess.run([pip_path, "install", "--upgrade", "pip"], check=True)
        # Install requirements
        req_file = os.path.join(os.path.dirname(__file__), "requirements.txt")
        subprocess.run([pip_path, "install", "-r", req_file], check=True)
        print_hud("Toutes les dépendances Python ont été installées avec succès !", "green")
    except Exception as e:
        print_hud(f"Erreur lors de l'installation des dépendances : {e}", "red")
        print_hud("Remarque : Essayez d'installer manuellement avec 'source venv/bin/activate && pip install -r requirements.txt'", "yellow")

    print_hud("======================================================", "bold")
    print_hud("CONFIGURATION DE J.A.R.V.I.S. TERMINÉE AVEC SUCCÈS !", "green")
    print_hud("Pour lancer l'assistant vocal local, exécutez :", "cyan")
    print_hud("  source venv/bin/activate && python server.py", "green")
    print_hud("======================================================", "bold")

if __name__ == "__main__":
    main()
