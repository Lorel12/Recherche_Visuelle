import os
import numpy as np
import pandas as pd  
import torch
from flask import Flask, request, render_template, jsonify, send_from_directory
from PIL import Image
from pathlib import Path

from engine import ImageEncoder  

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "clothing-dataset" / "images.csv"
EMBEDDINGS_PATH = BASE_DIR / "Images" / "saved_visual_index" / "embeddings.npy"
IMAGES_DIR = BASE_DIR / "clothing-dataset" / "images"

device = "cuda" if torch.cuda.is_available() else "cpu"
encoder = ImageEncoder(device=device)

embeddings = np.load(str(EMBEDDINGS_PATH))

df = pd.read_csv(str(CSV_PATH))
df_cleaned = df[~df['label'].isin(['Not sure', 'Skip'])].reset_index(drop=True)

image_files = df_cleaned['image'].tolist()

print(f"Index vectoriel chargé : {embeddings.shape[0]} embeddings.")
print(f"Catalogue d'images nettoyé : {len(image_files)} fichiers valides.")

assert len(image_files) == embeddings.shape[0], f"Erreur : Alignement rompu ! {len(image_files)} images vs {embeddings.shape[0]} embeddings."

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/search", methods=["POST"])
def search():
    if "image" not in request.files:
        return jsonify({"error": "Aucune image fournie"}), 400
    
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Fichier vide"}), 400

    try:
        query_image = Image.open(file.stream).convert("RGB")
        query_embedding = encoder.encode(query_image)
        
        similarities = np.dot(embeddings, query_embedding)
        
        top_k = 5
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                "image_name": str(image_files[idx]),
                "score": float(similarities[idx]),
                "category": df_cleaned.loc[idx, 'label']
            })
            
        return jsonify({"status": "success", "results": results})

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    

@app.route('/dataset-images/<filename>')
def serve_image(filename):
    if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        filename = f"{filename}.jpg"
        
    return send_from_directory(IMAGES_DIR.as_posix(), filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)