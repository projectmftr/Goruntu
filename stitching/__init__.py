"""
stitching — SIFT/ORB/AKAZE + homografi tabanlı panorama oluşturma paketi.

Proje 12: Temel Görüntü Birleştirme (Image Stitching)
"""
from .pipeline import Config, Result, stitch, load_images

__all__ = ["Config", "Result", "stitch", "load_images"]
__version__ = "2.0.0"
