import os
import pandas as pd
from PIL import Image

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def scan_image_directory(root: str, csv_path: str = "clothing-dataset/images.csv") -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Le fichier CSV est introuvable : {csv_path}")

    df_csv = pd.read_csv(csv_path)
    df_csv = df_csv[df_csv["label"].notna() & (~df_csv["label"].isin(["Not sure", "Skip"]))]
    mapping_categories = dict(zip(df_csv["image"].astype(str), df_csv["label"]))

    records = []
    
    if os.path.exists(root):
        for fname in sorted(os.listdir(root)):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in SUPPORTED_EXT:
                continue
                
            img_id = os.path.splitext(fname)[0]
            
            if img_id not in mapping_categories:
                continue
                
            category = mapping_categories[img_id]
            path = os.path.join(root, fname)
            
            rec = {
                "path": path.replace("\\", "/"), 
                "filename": fname, 
                "category": str(category),
                "width": None, 
                "height": None, 
                "valid": False
            }
            try:
                with Image.open(path) as img:
                    rec["width"]  = img.width
                    rec["height"] = img.height
                    rec["valid"]  = True
            except Exception:
                pass 
            records.append(rec)
    return pd.DataFrame(records)

# on ne prend que les images aux bonnes dimensions
def clean_dataset(df: pd.DataFrame, min_size: int = 32, verbose: bool = True) -> pd.DataFrame:
    n_before = len(df)

    if n_before == 0:
        if verbose: print(" Le DataFrame initial est vide.")
        return df

    df = df[df["valid"]].copy()
    df = df[df["width"]  >= min_size].copy()
    df = df[df["height"] >= min_size].copy()
    df = df.drop_duplicates(subset="path")
    df = df.reset_index(drop=True)

    n_after = len(df)
    if verbose:
        print(f"Images avant nettoyage : {n_before}")
        print(f"Images après nettoyage : {n_after} (supprimées : {n_before - n_after})")
        print(f"Catégories trouvées : {sorted(df['category'].unique())}")
        print(df["category"].value_counts().to_string())

    return df


def load_dataset(
    image_root: str = "clothing-dataset/images",
    csv_path: str = "clothing-dataset/images.csv",
    manifest_path: str = "clothing_manifest.json",
    force_rescan: bool = False,
    min_size: int = 32
) -> pd.DataFrame:

    # on charge depuis le cache JSON 
    if not force_rescan and os.path.exists(manifest_path):
        print(f"Chargement du manifeste depuis le cache : {manifest_path}")
        return pd.read_json(manifest_path)

    print(f" Analyse du fichier CSV : {csv_path}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Le fichier CSV est introuvable au chemin : {csv_path}")

    df_raw = pd.read_csv(csv_path)

    valid_records = []
    
    print(" Vérification de l'existence et de l'intégrité des images")
    for _, row in df_raw.iterrows():
        img_id = row['image']
        label = row['label']
        
        # Filtrer les lignes invalides ou sans étiquette précise
        if pd.isna(label) or label in ["Not sure", "Skip"]:
            continue

        # Reconstitution du chemin complet de l'image 
        img_name = f"{img_id}.jpg"
        img_path = os.path.join(image_root, img_name)

        if os.path.exists(img_path):
            try:
                # Validation rapide des dimensions minimales
                with Image.open(img_path) as img:
                    width, height = img.size
                    if width >= min_size and height >= min_size:
                        valid_records.append({
                            "path": img_path.replace("\\", "/"), # Standardisation 
                            "category": str(label)              
                        })
            except Exception:
                continue

    # df final
    df_clean = pd.DataFrame(valid_records)
    
    if df_clean.empty:
        print(" Aucune image valide n'a été trouvée.")
        return df_clean

    # on save dans le cache
    df_clean.to_json(manifest_path, indent=4)
    print(f" {len(df_clean)} images indexées et sauvegardées dans {manifest_path}")
    
    return df_clean