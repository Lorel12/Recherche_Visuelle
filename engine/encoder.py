import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from typing import Union, Tuple

import cv2
from tqdm import tqdm

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

EMBEDDING_DIM = 2048   

class ImageEncoder:

    def __init__(self, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_model()
        print(f"ResNet50 initialisé sur l'appareil : {self.device.upper()}")
        print(f"Dimension des embeddings configurée : {EMBEDDING_DIM}")

    def _build_model(self) -> nn.Module:
        try:
            weights = models.ResNet50_Weights.DEFAULT
            backbone = models.resnet50(weights=weights)
            print("[Encoder] Poids ImageNet chargés avec succès.")
        except Exception:
            print("Échec du téléchargement en ligne des poids.")
            print("==> Mode fallback activé : Initialisation avec poids aléatoires.")
            backbone = models.resnet50(weights=None)

        # on extrait les couches jusqu'au bloc d'activation avgpool 
        model = nn.Sequential(*list(backbone.children())[:-1])
        model.eval()
        model.to(self.device)
        return model

    @staticmethod
    def preprocess(image: Union[str, Image.Image]) -> torch.Tensor:
        if isinstance(image, str):
            img = Image.open(image).convert("RGB")
        else:
            img = image.convert("RGB")
        return TRANSFORM(img).unsqueeze(0)  # (1, 3, 224, 224)

    @torch.no_grad()
    def encode(self, image: Union[str, Image.Image]) -> np.ndarray:
        tensor = self.preprocess(image).to(self.device)
        feat = self.model(tensor)   # (1, 2048, 1, 1)
        feat = feat.squeeze().cpu().numpy()       # 1D (2048,)
        
        # Normalisation L2
        norm = np.linalg.norm(feat)
        return feat / (norm + 1e-10)

    @torch.no_grad()
    def encode_batch(self, image_paths: list, batch_size: int = 16) -> Tuple[np.ndarray, list]:
        from tqdm import tqdm

        all_embeddings = []
        valid_paths = []

        for start in tqdm(range(0, len(image_paths), batch_size), desc="Encodage batch", unit="batch"):
            batch_paths = image_paths[start : start + batch_size]
            tensors = []

            for path in batch_paths:
                try:
                    t = self.preprocess(path)
                    tensors.append(t)
                    valid_paths.append(path)
                except Exception as e:
                    print(f" Image ignorée ({path}): {e}")

            if not tensors:
                continue

            # Concatenation et inference
            batch_tensor = torch.cat(tensors, dim=0).to(self.device)
            feats = self.model(batch_tensor)
            feats = feats.squeeze(-1).squeeze(-1).cpu().numpy()  # Forme (B, 2048)

            # Normalisation L2 par ligne
            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            feats = feats / (norms + 1e-10)
            all_embeddings.append(feats)

        embeddings = np.vstack(all_embeddings) if all_embeddings else np.empty((0, EMBEDDING_DIM))
        return embeddings, valid_paths

class ColorHistogramEncoder:

    def __init__(self, bins: int = 32):
        self.bins = bins
        # 3 canaux HSV × bins = vecteur de taille 3*bins
        self.embedding_dim = bins * 3

    def encode(self, image) -> np.ndarray:
        if isinstance(image, str):
            img = np.array(Image.open(image).convert("RGB"))
        else:
            img = np.array(image.convert("RGB"))
        
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        hist = []
        for ch in range(3):
            h = np.histogram(hsv[:,:,ch], bins=self.bins, range=(0,256))[0]
            hist.append(h.astype(np.float32))
        
        feat = np.concatenate(hist)
        norm = np.linalg.norm(feat)
        return feat / (norm + 1e-10)

    def encode_batch(self, image_paths: list, batch_size: int = 64):
        embeddings, valid_paths = [], []
        for path in tqdm(image_paths, desc="Encodage histogramme", unit="img"):
            try:
                embeddings.append(self.encode(path))
                valid_paths.append(path)
            except Exception as e:
                print(f"Image ignorée ({path}): {e}")
        return np.vstack(embeddings) if embeddings else np.empty((0, self.embedding_dim)), valid_paths


class PixelEncoder:
    def __init__(self, size: int = 32):
        self.size = size
        self.embedding_dim = size * size * 3

    def encode(self, image) -> np.ndarray:
        if isinstance(image, str):
            img = Image.open(image).convert("RGB")
        else:
            img = image.convert("RGB")
        img = img.resize((self.size, self.size))
        feat = np.array(img).flatten().astype(np.float32)
        norm = np.linalg.norm(feat)
        return feat / (norm + 1e-10)

    def encode_batch(self, image_paths: list, batch_size: int = 64):
        from tqdm import tqdm
        embeddings, valid_paths = [], []
        for path in tqdm(image_paths, desc="Encodage pixels", unit="img"):
            try:
                embeddings.append(self.encode(path))
                valid_paths.append(path)
            except Exception as e:
                print(f"Image ignorée ({path}): {e}")
        return np.vstack(embeddings) if embeddings else np.empty((0, self.embedding_dim)), valid_paths