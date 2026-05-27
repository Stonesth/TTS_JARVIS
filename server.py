import os
import sys
from flask import Flask, request, send_file, render_template_string

# Import our vocal synthesis module
try:
    from jarvis_speech import generate_jarvis_speech
except ImportError:
    # Handle pathing
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from jarvis_speech import generate_jarvis_speech

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Custom route to serve the J.A.R.V.I.S. Dashboard index.html
@app.route('/')
def index():
    html_path = os.path.join(BASE_DIR, "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            content = f.read()
        return content
    return "<h1>Erreur : index.html introuvable dans le répertoire racine</h1>", 404

# Route to serve style.css
@app.route('/style.css')
def stylesheet():
    css_path = os.path.join(BASE_DIR, "style.css")
    if os.path.exists(css_path):
        return send_file(css_path, mimetype="text/css")
    return "Style introuvable", 404

# Route to serve the downloaded J.A.R.V.I.S. voice reference sample
@app.route('/audio_reference')
def audio_reference():
    ref_path = os.path.join(BASE_DIR, "jarvis_ref.wav")
    if os.path.exists(ref_path):
        return send_file(ref_path, mimetype="audio/wav")
    return "Référence introuvable", 404

# Core API Endpoint for Local High-Fidelity J.A.R.V.I.S. Voice Synthesis
@app.route('/synthesize', methods=['POST', 'GET'])
def synthesize():
    # Retrieve parameters from query string (GET) or JSON/Form (POST)
    if request.method == 'POST':
        if request.is_json:
            data = request.json
        else:
            data = request.form
        text = data.get('text', '')
        model = data.get('model', 'kokoro')
        pitch = float(data.get('pitch', 1.0))
        rate = float(data.get('rate', 1.25))
        voice = data.get('voice', 'bm_george')
    else:
        text = request.args.get('text', '')
        model = request.args.get('model', 'kokoro')
        pitch = float(request.args.get('pitch', 1.0))
        rate = float(request.args.get('rate', 1.25))
        voice = request.args.get('voice', 'bm_george')

    if not text:
        return {"error": "Aucun texte fourni pour la synthèse vocale."}, 400

    # Ensure output cache directory exists
    cache_dir = os.path.join(BASE_DIR, "audio_cache")
    os.makedirs(cache_dir, exist_ok=True)
    
    # Generate unique audio output filename
    output_filename = "jarvis_speech.wav"
    output_path = os.path.join(cache_dir, output_filename)

    try:
        # Run local synthesis
        generate_jarvis_speech(
            text=text,
            output_path=output_path,
            model_type=model,
            pitch=pitch,
            rate=rate,
            voice=voice
        )
        # Send file back to web interface
        return send_file(output_path, mimetype="audio/wav")
    except Exception as e:
        print(f"[ERREUR SERVEUR] Échec de la synthèse locale : {e}")
        return {"error": f"Échec de la synthèse vocale : {str(e)}"}, 500

if __name__ == "__main__":
    print("====================================================")
    print("SERVEUR VOCAL LOCAL J.A.R.V.I.S. INITIALISÉ")
    print("Ouvrez l'adresse suivante dans votre navigateur :")
    print("👉 http://localhost:5001")
    print("====================================================")
    
    # Run server on port 5001 to avoid common macOS system AirPlay conflict on 5000
    app.run(host="127.0.0.1", port=5001, debug=True)
