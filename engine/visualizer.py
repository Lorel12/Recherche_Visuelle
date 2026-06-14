import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from typing import Optional
import seaborn as sns

CATEGORY_COLORS = {
    "T-Shirt": "#E07B54",    
    "Shirt": "#D95F02",       
    "Top": "#F4A261",      
    "Blouse": "#E76F51",     
    "Blazer": "#B56576",    
    "Hoodie": "#9A7B56",      
    "Outwear": "#6F4E37",    
    "Polo": "#E6B800",        

    "Pants": "#4A6FA5",      
    "Shorts": "#1F78B4",      
    "Skirt": "#9B5DE5",       
    "Dress": "#C06BA0",       

    "Shoes": "#2A9D8F",     
    "Hat": "#40916C",       

    "Body": "#A8DADC",     
    "Undershirt": "#D3D3D3",  
    
    "Skip": "#A0A0A0",       
    "Other": "#808080",       
    "Not sure": "#BCBD22"     
}

DEFAULT_COLOR = "#666666"

def _cat_color(cat: str) -> str:
    return CATEGORY_COLORS.get(cat, DEFAULT_COLOR)

def plot_dataset_stats(df: pd.DataFrame, save_path: Optional[str] = None) -> None:
    counts = df["category"].value_counts()
    colors = [_cat_color(c) for c in counts.index]

    fig, axes = plt.subplots(1, 1, figsize=(16, 7))
    fig.suptitle("Analyse de la distribution du Clothing Dataset", fontsize=14, fontweight="bold")

    # Graphique à barres
    ax = axes
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_title("Volume d'images par catégorie")
    ax.set_xlabel("Catégories")
    ax.set_ylabel("Effectifs")
    ax.tick_params(axis="x", rotation=30)
    #for bar, val in zip(bars, counts.values):
        #ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, str(val), ha="center", va="bottom")

def show_query_results(query_path: str, results: pd.DataFrame, top_k: int = 5, save_path: Optional[str] = None) -> None:
    n_show = min(top_k, len(results))
    n_cols = n_show + 1
    fig, axes = plt.subplots(1, n_cols, figsize=(3 * n_cols, 4))
    fig.patch.set_facecolor("#F8F7F4")

    # Affichage de l'image de requete originale
    ax = axes[0]
    img = Image.open(query_path).convert("RGB")
    ax.imshow(img)
    ax.set_title("Image Requête", fontsize=11, fontweight="bold", color="#222222")
    ax.axis("off")

    # Affichage de la liste des resultats classes par pertinence
    for i, (_, row) in enumerate(results.head(n_show).iterrows()):
        ax = axes[i + 1]
        try:
            res_img = Image.open(row["path"]).convert("RGB")
            ax.imshow(res_img)
        except Exception:
            ax.text(0.5, 0.5, "Fichier\nmanquant", ha="center", va="center", transform=ax.transAxes, color="gray")

        score = row.get("similarity_score", 0.0)
        cat = row.get("category", "?")
        ax.set_title(f"#{i+1} - {cat}\nSim: {score:.3f}", fontsize=10, color="#333333")
        ax.axis("off")

    fig.suptitle(f"Top-{n_show} Correspondances Visuelles (Similarité Cosinus)", fontsize=13, fontweight="bold", y=1.05)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

def plot_embedding_space(embeddings: np.ndarray, df: pd.DataFrame, method: str = "pca", save_path: Optional[str] = None) -> None:
    print(f" Calcul de la réduction dimensionnelle 2D via {method.upper()}...")

    if method.lower() == "pca":
        from sklearn.decomposition import PCA
        projector = PCA(n_components=2, random_state=42)
        coords = projector.fit_transform(embeddings)
        var = projector.explained_variance_ratio_
        xlabel, ylabel = f"PC1 ({var[0]*100:.1f}% var)", f"PC2 ({var[1]*100:.1f}% var)"
    elif method.lower() == "tsne":
        from sklearn.manifold import TSNE
        perplexity_val = min(30, max(5, len(embeddings) // 4))
        projector = TSNE(n_components=2, perplexity=perplexity_val, random_state=42, max_iter=1000)
        coords = projector.fit_transform(embeddings)
        xlabel, ylabel = "t-SNE dimension 1", "t-SNE dimension 2"
    else:
        raise ValueError(f"Méthode '{method}' non supportée.")

    categories = df["category"].values
    unique_cats = sorted(set(categories))

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#F8F7F4")
    ax.set_facecolor("#F8F7F4")

    for cat in unique_cats:
        mask = categories == cat
        ax.scatter(coords[mask, 0], coords[mask, 1], label=cat, color=_cat_color(cat), s=60, alpha=0.8, edgecolors="white", linewidths=0.3)

    ax.set_title(f"Topographie de l'espace latent des vêtements ({method.upper()})", fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(title="Catégories")
    ax.grid(True, linestyle="--", alpha=0.2)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()

def plot_similarity_heatmap(embeddings, df, save_path=None):
    # Calcul des centroïdes et de la matrice de similarité cosinus
    categories = sorted(df["category"].unique())
    centroids = []
    for cat in categories:
        cat_embeds = embeddings[df["category"] == cat]
        centroids.append(cat_embeds.mean(axis=0))
    
    centroids = np.array(centroids)
    # Matrice de similarité cosinus (produit scalaire )
    sim_matrix = np.dot(centroids, centroids.T)
    
    # Création d'un masque pour cacher la moitié supérieure diagonale
    mask = np.triu(np.ones_like(sim_matrix, dtype=bool), k=1)

    # Configuration de la figure (on agrandit la taille pour aérer le texte)
    plt.figure(figsize=(14, 11))
    
    # Affichage via Seaborn avec ajustement des contrastes (vmin/vmax)
    # On resserre la palette entre 0.4 et 0.95 pour faire ressortir les différences
    sns.heatmap(
        sim_matrix, 
        mask=mask,
        xticklabels=categories, 
        yticklabels=categories,
        annot=True, # Affiche les valeurs
        fmt=".3f", # 3 decimale
        cmap="YlOrRd",         
        vmin=sim_matrix.min(),  # borne inf
        vmax=1.0,         
        cbar_kws={'label': 'Score de similarité cosinus ajusté'},
        annot_kws={"size": 9}   # on reduit la taille des scores
    )
    
    plt.title("Proximité sémantique inter-catégories (Format Épuré)", fontsize=14, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()