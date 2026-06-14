from .encoder import ImageEncoder, EMBEDDING_DIM, ColorHistogramEncoder, PixelEncoder
from .dataset import load_dataset, scan_image_directory, clean_dataset
from .search_engine import VisualSearchEngine
from .visualizer import (plot_dataset_stats, show_query_results,
    plot_embedding_space, plot_similarity_heatmap)

__all__ = [
    "ImageEncoder", "EMBEDDING_DIM", "ColorHistogramEncoder", "PixelEncoder"
    "load_dataset", "scan_image_directory", "clean_dataset",
    "VisualSearchEngine",
    "plot_dataset_stats", "show_query_results",
    "plot_embedding_space", "plot_similarity_heatmap",
]