import os
import pandas as pd
from PIL import Image

def load_dataset(
    image_root: str = "clothing-dataset/images",
    csv_path: str = "clothing-dataset/images.csv",
    manifest_path: str = "clothing_manifest.json",
    force_rescan: bool = False,
    min_size: int = 32
) -> pd.DataFrame:

    # on charge depuis le cache JSON 
    if not force_rescan and os.path.exists(manifest_path):
        print(f" Chargement du manifeste depuis le cache : {manifest_path}")
        return pd.read_json(manifest_path)

    print(f" Analyse du fichier CSV : {csv_path}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Le fichier CSV est introuvable au chemin : {csv_path}")

    # on lit le fichier images.csv
    df_raw = pd.read_csv(csv_path)

    valid_records = []
    
    print(" Vérification de l'existence et de l'intégrité des images...")
    for _, row in df_raw.iterrows():
        img_id = row['image']
        label = row['label']
        
        # Filtrer les lignes invalides ou sans étiquette précise
        if pd.isna(label) or label in ["Not sure", "Skip"]:
            continue

        # Reconstitution du chemin complet de l'image (.jpg est l'extension de ce dataset)
        img_name = f"{img_id}.jpg"
        img_path = os.path.join(image_root, img_name)

        # Vérification de l'existence physique du fichier
        if os.path.exists(img_path):
            try:
                # Validation rapide des dimensions minimales
                with Image.open(img_path) as img:
                    width, height = img.size
                    if width >= min_size and height >= min_size:
                        valid_records.append({
                            "path": img_path.replace("\\", "/"), 
                            "category": str(label)               
                        })
            except Exception:
                continue

    # on cree le df final
    df_clean = pd.DataFrame(valid_records)
    
    if df_clean.empty:
        print("Aucune image valide n'a été trouvée. ")
        return df_clean

    return df_clean