"""
Değerlendirme ölçütleri.

  * Yeniden izdüşüm hatası (RMSE): inlier noktaların H ile taşındıktan sonra
    karşılıklarına uzaklığının karesel ortalamasının kökü (piksel). Hizalama doğruluğu.
  * Inlier oranı: RANSAC'ın doğru kabul ettiği eşleşmelerin oranı. Eşleştirme kalitesi.
  * SSIM (Wang vd., 2004) ve PSNR: Warp sonrası komşu görüntülerin örtüşen
    bölgelerinin benzerliği. İyi hizalanmış görüntülerde örtüşme neredeyse aynıdır.
  * Süre: her aşamanın çalışma süresi.
"""
import time
from contextlib import contextmanager

import cv2
import numpy as np


class Timer:
    def __init__(self):
        self.times = {}

    @contextmanager
    def __call__(self, name):
        t = time.perf_counter()
        yield
        self.times[name] = self.times.get(name, 0) + time.perf_counter() - t


def ssim_map(a, b):
    """Gauss pencereli SSIM haritası (σ = 1.5, 11x11), gri tonlu float görüntüler için."""
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    a, b = a.astype(np.float64), b.astype(np.float64)
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_a, mu_b = blur(a), blur(b)
    saa = blur(a * a) - mu_a ** 2
    sbb = blur(b * b) - mu_b ** 2
    sab = blur(a * b) - mu_a * mu_b
    return ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))


def overlap_quality(imgs, masks, pairs):
    """Her (i, j) çifti için örtüşmede SSIM ve PSNR."""
    out = []
    for i, j in pairs:
        ov = masks[i] & masks[j]
        ov = cv2.erode(ov.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        if ov.sum() < 100:
            out.append((i, j, float("nan"), float("nan"), 0))
            continue
        ys, xs = np.where(ov)
        sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        ga = cv2.cvtColor(imgs[i][sl], cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(imgs[j][sl], cv2.COLOR_BGR2GRAY)
        o = ov[sl]
        s = float(ssim_map(ga, gb)[o].mean())
        mse = float(np.mean((ga[o].astype(np.float64) - gb[o]) ** 2))
        psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-9))
        out.append((i, j, s, float(psnr), int(o.sum())))
    return out


def seam_step(pano, label, offset=6):
    """
    Dikiş görünürlüğü: dikiş pikselinin solundaki ve sağındaki (offset piksel uzakta)
    yumuşatılmış parlaklık farkının ortalaması (0-255). Pozlama farkı ya da sert
    geçiş varsa yüksek, görünmez dikişte düşüktür.
    """
    gray = cv2.GaussianBlur(cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 3)
    H, W = label.shape
    ys, xs = np.where((label[:, 1:] != label[:, :-1]) & (label[:, 1:] >= 0) & (label[:, :-1] >= 0))
    keep = (xs - offset >= 0) & (xs + offset + 1 < W)
    ys, xs = ys[keep], xs[keep]
    ok = (label[ys, xs - offset] >= 0) & (label[ys, xs + offset + 1] >= 0)
    if ok.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs(gray[ys[ok], xs[ok] - offset] - gray[ys[ok], xs[ok] + offset + 1])))
