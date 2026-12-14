"""
Adım 2 — Homografi matrisinin hesaplanması.

Homografi H, bir düzlemdeki (veya kendi merkezi etrafında dönen bir kameranın
gördüğü) noktaları başka bir görüntüye taşıyan 3x3 projektif dönüşümdür:

    [x', y', w']^T = H [x, y, 1]^T ,   (x'/w', y'/w') = hedef piksel

8 serbestlik derecesi vardır; en az 4 nokta eşleşmesi gerekir (DLT).
Yanlış eşleşmelere karşı RANSAC ailesinden bir yöntemle sağlam kestirim yapılır.
"""
import cv2
import numpy as np


def points(kp1, kp2, matches):
    p1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    p2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    return p1, p2


def estimate(p1, p2, method="magsac", thresh=3.0):
    """
    p1 -> p2 homografisi. method: 'ransac' (Fischler & Bolles, 1981) veya
    'magsac' (USAC_MAGSAC; Barath vd., 2020 — eşik seçimine daha az duyarlı).
    Dönüş: H (3x3), inlier maskesi (bool dizisi).
    """
    if len(p1) < 4:
        raise RuntimeError(f"Yetersiz eşleşme: {len(p1)} (en az 4 gerekli)")
    flag = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC) if method == "magsac" else cv2.RANSAC
    H, mask = cv2.findHomography(p1.reshape(-1, 1, 2), p2.reshape(-1, 1, 2), flag,
                                 thresh, maxIters=10000, confidence=0.999)
    if H is None:
        raise RuntimeError("Homografi hesaplanamadı.")
    return H / H[2, 2], mask.ravel().astype(bool)


def reprojection_errors(H, p1, p2):
    """Her nokta için ||H·p1 - p2|| (piksel)."""
    proj = cv2.perspectiveTransform(p1.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)
    return np.linalg.norm(proj - p2, axis=1)


def rmse(H, p1, p2):
    e = reprojection_errors(H, p1, p2)
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")


def dlt(p1, p2):
    """
    Eğitim amaçlı: normalize edilmiş DLT ile homografi (Hartley & Zisserman, 4.4).
    OpenCV sonucu ile karşılaştırmak için testlerde kullanılır.
    """
    def normalize(p):
        c = p.mean(0)
        s = np.sqrt(2) / np.mean(np.linalg.norm(p - c, axis=1))
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        ph = np.c_[p, np.ones(len(p))] @ T.T
        return ph, T

    a, Ta = normalize(np.asarray(p1, float))
    b, Tb = normalize(np.asarray(p2, float))
    A = []
    for (x, y, _), (u, v, _) in zip(a, b):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Tb) @ Hn @ Ta
    return H / H[2, 2]
