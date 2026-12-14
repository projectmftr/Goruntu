"""
Adım 1 — Anahtar nokta tespiti ve eşleştirme.

Desteklenen dedektörler:
    sift  : Ölçek ve dönmeye dayanıklı, 128 boyutlu kayan noktalı tanımlayıcı (Lowe, 2004)
    orb   : FAST köşe + yönlendirilmiş BRIEF, 256 bitlik ikili tanımlayıcı (Rublee vd., 2011)
    akaze : Doğrusal olmayan ölçek uzayı, ikili M-LDB tanımlayıcı (Alcantarilla vd., 2013)
"""
import cv2
import numpy as np

DETECTORS = ("sift", "orb", "akaze")


def create_detector(name, n_features=8000):
    name = name.lower()
    if name == "sift":
        return cv2.SIFT_create(nfeatures=n_features)
    if name == "orb":
        return cv2.ORB_create(nfeatures=n_features, scaleFactor=1.2, nlevels=10)
    if name == "akaze":
        # OpenCV 4.x: cv2.AKAZE_create, OpenCV 5.x: cv2.xfeatures2d.AKAZE_create
        make = getattr(cv2, "AKAZE_create", None) or cv2.xfeatures2d.AKAZE_create
        return make(threshold=0.0005)
    raise ValueError(f"Bilinmeyen dedektör: {name}")


def descriptor_norm(name):
    """SIFT kayan noktalı (L2); ORB ve AKAZE ikili (Hamming) tanımlayıcı üretir."""
    return cv2.NORM_L2 if name.lower() == "sift" else cv2.NORM_HAMMING


def detect(img, name="sift", mask=None, use_clahe=True):
    """
    Gri tonlamaya çevirir, isteğe bağlı CLAHE ile yerel kontrastı artırır
    (beyaz duvar/tavan gibi düşük dokulu bölgelerde daha çok nokta bulunur)
    ve anahtar nokta + tanımlayıcıları döndürür.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if use_clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if mask is not None:
        mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
    kps, des = create_detector(name).detectAndCompute(gray, mask)
    return kps, des


def match(des1, des2, name="sift", ratio=0.75, cross_check=True):
    """
    k-NN (k=2) eşleştirme + Lowe oran testi:
        d(en iyi) < ratio * d(ikinci en iyi)  ise eşleşme ayırt edicidir.
    cross_check=True ise ayrıca A->B ve B->A yönlerinde aynı çiftin seçilmesi istenir.
    """
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return []
    matcher = cv2.BFMatcher(descriptor_norm(name))

    def one_way(a, b):
        out = {}
        for pair in matcher.knnMatch(a, b, k=2):
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                out[pair[0].queryIdx] = pair[0]
        return out

    fwd = one_way(des1, des2)
    if not cross_check:
        return list(fwd.values())
    bwd = one_way(des2, des1)
    return [m for q, m in fwd.items() if m.trainIdx in bwd and bwd[m.trainIdx].trainIdx == q]
