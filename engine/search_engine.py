import os
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
from sklearn.neighbors import NearestNeighbors

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

class VisualSearchEngine:

    def __init__(self, backend: str = "auto"):
        if backend == "auto":
            self.backend = "faiss" if FAISS_AVAILABLE else "sklearn"
        else:
            self.backend = backend

        self._index = None # Index de recherche sous-jacent
        self._df = None # Stockage des metadonnees associees
        self._embeddings = None  # matrice des features (N, D)
        self._built = False

        print(f"SearchEngine ==> Backend sélectionné : {self.backend.upper()}")
        if self.backend == "faiss" and not FAISS_AVAILABLE:
            raise ImportError(" FAISS est introuvable.")

    def build_index(self, embeddings: np.ndarray, df: pd.DataFrame) -> None:
        assert len(embeddings) == len(df), "Incohérence : le nombre d'embeddings diffère du nombre de lignes du DataFrame."

        self._embeddings = embeddings.astype(np.float32)
        self._df = df.reset_index(drop=True)
        N, D = self._embeddings.shape

        if self.backend == "faiss":
            # IndexFlatIP calcule le produit scalaire. Sur des vecteurs de norme L2=1, 
            # similarite cosinus
            self._index = faiss.IndexFlatIP(D)
            self._index.add(self._embeddings)
            print(f" Index FAISS prêt : {N} éléments × {D} dimensions")
        else:
            self._index = NearestNeighbors(
                n_neighbors=min(N, 20),
                metric="cosine",
                algorithm="brute",
                n_jobs=-1,
            )
            self._index.fit(self._embeddings)
            print(f"Index Sklearn prêt : {N} éléments × {D} dimensions")

        self._built = True

    def query(self, query_embedding: np.ndarray, top_k: int = 5, exclude_self: bool = True) -> pd.DataFrame:
        if not self._built:
            raise RuntimeError("L'index doit être construit via build_index() ou chargé via load().")

        vec = query_embedding.astype(np.float32).reshape(1, -1)
        # Normalisation L2 de précaution
        norm = np.linalg.norm(vec)
        vec = vec / (norm + 1e-10)

        # on ajuste le nbre d'elements recherches
        k_search = min(top_k + (1 if exclude_self else 0), len(self._df))

        if self.backend == "faiss":
            scores, indices = self._index.search(vec, k_search)
            scores = scores[0]
            indices = indices[0]
            
            if exclude_self:
                # on filtre les correspondances exactes
                mask = scores < 0.9999
                scores = scores[mask]
                indices = indices[mask]
        else:
            distances, indices = self._index.kneighbors(vec, n_neighbors=k_search)
            # Conversion de la distance cosinus Sklearn en score de similarité cosinus
            scores = 1.0 - distances[0]
            indices = indices[0]
            
            if exclude_self:
                mask = scores < 0.9999
                scores = scores[mask]
                indices = indices[mask]

        results = self._df.iloc[indices[:top_k]].copy()
        results["similarity_score"] = scores[:top_k]
        results["rank"] = range(1, len(results) + 1)
        return results.reset_index(drop=True)

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        np.save(os.path.join(directory, "embeddings.npy"), self._embeddings)
        self._df.to_csv(os.path.join(directory, "metadata.csv"), index=False)
        
        if self.backend == "faiss":
            faiss.write_index(self._index, os.path.join(directory, "faiss.index"))
        print(f"[SearchEngine] Index sauvegardé avec succès dans : {directory}/")

    def load(self, directory: str) -> None:
        self._embeddings = np.load(os.path.join(directory, "embeddings.npy"))
        self._df = pd.read_csv(os.path.join(directory, "metadata.csv"))
        N, D = self._embeddings.shape

        if self.backend == "faiss":
            self._index = faiss.read_index(os.path.join(directory, "faiss.index"))
        else:
            self._index = NearestNeighbors(n_neighbors=min(N, 20), metric="cosine", algorithm="brute", n_jobs=-1)
            self._index.fit(self._embeddings.astype(np.float32))

        self._built = True
        print(f" Index rechargé : {N} éléments × {D} dimensions depuis {directory}/")

    def stats(self) -> dict:
        if not self._built:
            return {}
        return {
            "n_images": len(self._df),
            "embedding_dim": self._embeddings.shape[1],
            "categories": self._df["category"].value_counts().to_dict(),
            "backend": self.backend,
        }