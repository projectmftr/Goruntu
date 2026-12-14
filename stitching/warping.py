"""
Adım 3 — Görüntülerin hizalanması (warping).

İki yol vardır:
  * planar     : Ödevin temel hâli. Homografiler referans görüntüye zincirlenir ve
                 cv2.warpPerspective ile tek bir düzleme taşınır.
  * cylindrical / spherical : Homografilerden elde edilen kamera rotasyonlarıyla
                 her piksel bir silindir ya da küre yüzeyine izdüşürülür. Geniş
                 açılarda düzlemsel izdüşümün kenarları aşırı germesini önler.
"""
import cv2
import numpy as np

MAX_CANVAS_PIXELS = 20e6  # bellek sınırı (~20 MP)


class Warped:
    """Ortak tuvaldeki bir görüntü: kendi kutusundaki pikseller, maske ve sol-üst köşe."""

    def __init__(self, img, mask, corner):
        self.img, self.mask, self.corner = img, mask, corner


def canvas_size(warped):
    x1 = max(w.corner[0] + w.img.shape[1] for w in warped)
    y1 = max(w.corner[1] + w.img.shape[0] for w in warped)
    return int(x1), int(y1)


def _normalize_corners(warped):
    x0 = min(w.corner[0] for w in warped)
    y0 = min(w.corner[1] for w in warped)
    for w in warped:
        w.corner = (int(w.corner[0] - x0), int(w.corner[1] - y0))
    W, H = canvas_size(warped)
    if W * H > MAX_CANVAS_PIXELS:
        raise RuntimeError(f"Panorama çok büyük ({W}x{H}). Görüntü sırası yanlış olabilir "
                           "(--order auto deneyin) ya da açı düzlemsel izdüşüm için fazla geniş "
                           "(--projection cylindrical kullanın).")
    return warped


def chain_homographies(order, pairs_get, ref):
    """Her görüntüyü referans görüntünün düzlemine taşıyan homografiler."""
    Hs = {order[ref]: np.eye(3)}
    for direction in (1, -1):
        k = ref
        while 0 <= k + direction < len(order):
            i, j = order[k], order[k + direction]
            # j -> i homografisi ile i'nin referans dönüşümünü birleştir
            Hji = pairs_get(j, i).H
            Hs[j] = Hs[i] @ Hji
            Hs[j] /= Hs[j][2, 2]
            k += direction
    return Hs


def warp_planar(images, Hs, order):
    out = []
    for idx in order:
        img, H = images[idx], Hs[idx]
        h, w = img.shape[:2]
        c = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2),
                                     H).reshape(-1, 2)
        x0, y0 = np.floor(c.min(0)).astype(int)
        x1, y1 = np.ceil(c.max(0)).astype(int)
        if (x1 - x0) * (y1 - y0) > MAX_CANVAS_PIXELS:
            raise RuntimeError("Düzlemsel izdüşümde görüntü aşırı gerildi; "
                               "--projection cylindrical kullanın.")
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
        size = (int(x1 - x0), int(y1 - y0))
        wi = cv2.warpPerspective(img, T @ H, size, flags=cv2.INTER_LINEAR)
        wm = cv2.warpPerspective(np.full((h, w), 255, np.uint8), T @ H, size,
                                 flags=cv2.INTER_NEAREST)
        out.append(Warped(wi, cv2.erode(wm, np.ones((3, 3), np.uint8)), (int(x0), int(y0))))
    return _normalize_corners(out)


def _surface_coords(d, surface):
    """Dünya ışını d -> (theta, v) yüzey koordinatı."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    theta = np.arctan2(x, z)
    r = np.sqrt(x * x + z * z)
    if surface == "spherical":
        v = np.arctan2(y, r)
    else:
        v = y / np.maximum(r, 1e-9)
    return theta, v


def _surface_rays(theta, v, surface):
    if surface == "spherical":
        return np.stack([np.sin(theta) * np.cos(v), np.sin(v), np.cos(theta) * np.cos(v)], -1)
    return np.stack([np.sin(theta), v, np.cos(theta)], -1)


def warp_rotation(images, R, f, order, surface="cylindrical", scale=None):
    """
    Her çıktı pikseli (u, v) = s·(theta, v) bir dünya ışınına çevrilir, kamera
    rotasyonu ile kamera koordinatına taşınır ve K ile kaynak piksele izdüşürülür
    (ters eşleme + cv2.remap). Böylece boşluksuz bir dönüşüm elde edilir.
    """
    s = scale or f
    out = []
    for idx in order:
        img = images[idx]
        h, w = img.shape[:2]
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)
        Kinv = np.linalg.inv(K)
        # Görüntü sınırlarını yüzeye taşıyarak kutuyu bul
        n = 64
        border = np.concatenate([
            np.c_[np.linspace(0, w, n), np.zeros(n)], np.c_[np.full(n, w), np.linspace(0, h, n)],
            np.c_[np.linspace(0, w, n), np.full(n, h)], np.c_[np.zeros(n), np.linspace(0, h, n)]])
        rays = (np.c_[border, np.ones(len(border))] @ Kinv.T) @ R[idx]
        th, vv = _surface_coords(rays, surface)
        u0, u1 = int(np.floor(th.min() * s)), int(np.ceil(th.max() * s))
        v0, v1 = int(np.floor(vv.min() * s)), int(np.ceil(vv.max() * s))
        if (u1 - u0) * (v1 - v0) > MAX_CANVAS_PIXELS:
            raise RuntimeError("Görüntü yüzeye taşınırken aşırı büyüdü; kamera tahmini hatalı olabilir.")
        uu, vg = np.meshgrid(np.arange(u0, u1, dtype=np.float32),
                             np.arange(v0, v1, dtype=np.float32))
        d = _surface_rays(uu / s, vg / s, surface)
        cam = d @ R[idx].T                       # dünya -> kamera
        z = cam[..., 2]
        valid = z > 1e-6
        zs = np.where(valid, z, 1)
        mx = (f * cam[..., 0] / zs + w / 2).astype(np.float32)
        my = (f * cam[..., 1] / zs + h / 2).astype(np.float32)
        mx[~valid] = -1
        my[~valid] = -1
        wi = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        wm = cv2.remap(np.full((h, w), 255, np.uint8), mx, my, cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT)
        out.append(Warped(wi, cv2.erode(wm, np.ones((3, 3), np.uint8)), (u0, v0)))
    return _normalize_corners(out)
