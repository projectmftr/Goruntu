"""
Örnek veri üretici.

Dokulu, düz bir sahneyi kendi merkezi etrafında dönen sanal bir kamerayla
farklı açılardan "fotoğraflar" ve veri/ornek/ klasörüne kaydeder. Gerçek
fotoğraf olmadan sistemi denemek için kullanılır:

    python ornek_veri.py
    python panorama.py veri/ornek/*.jpg -o panorama.jpg

Kamera açıları, odak uzaklığı ve fotoğraflar arası parlaklık farkı bilindiği
için sonuçlar (bulunan odak uzaklığı, sıra vb.) doğrulanabilir.
"""
import argparse
import os

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def make_scene(w=5000, h=3400, seed=0):
    """Rastgele daire, dikdörtgen ve yazılardan oluşan dokulu bir 'duvar'."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 200, np.uint8)
    # yumuşak arka plan gradyanı
    gx = np.linspace(0, 1, w)[None, :, None]
    gy = np.linspace(0, 1, h)[:, None, None]
    img = np.clip(img + (40 * gx - 20 * gy), 0, 255).astype(np.uint8)
    for _ in range(int(2200 * w * h / (3200 * 1600))):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        t = rng.integers(0, 3)
        if t == 0:
            cv2.circle(img, (x, y), int(rng.integers(4, 34)), c, -1, cv2.LINE_AA)
        elif t == 1:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(6, 60)), y + int(rng.integers(6, 60))), c, -1)
        else:
            cv2.putText(img, "CV", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, c, 2, cv2.LINE_AA)
    return img


def render(scene, yaw, pitch, f, size, scene_f=1000.0):
    """Dünya->kamera rotasyonu R olan kameranın z=1 düzlemindeki sahneyi görüntüsü."""
    R = Rotation.from_euler("yx", [yaw, pitch], degrees=True).as_matrix()
    w, h = size
    sh, sw = scene.shape[:2]
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rays = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones_like(u)], -1) @ R
    mx = (scene_f * rays[..., 0] / rays[..., 2] + sw / 2).astype(np.float32)
    my = (scene_f * rays[..., 1] / rays[..., 2] + sh / 2).astype(np.float32)
    return cv2.remap(scene, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def main():
    ap = argparse.ArgumentParser(description="Sentetik örnek panorama verisi üretir")
    ap.add_argument("-o", "--out", default="veri/ornek")
    ap.add_argument("-n", type=int, default=5, help="Fotoğraf sayısı")
    ap.add_argument("--step", type=float, default=15.0, help="Fotoğraflar arası açı (derece)")
    ap.add_argument("--focal", type=float, default=620.0, help="Sanal kameranın odak uzaklığı (px)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    scene = make_scene()
    rng = np.random.default_rng(1)
    yaws = (np.arange(a.n) - (a.n - 1) / 2) * -a.step       # pozitif yaw sola bakar
    for k, yaw in enumerate(yaws):
        pitch = float(rng.uniform(-2, 2))                    # elde çekimdeki küçük eğim
        gain = float(rng.uniform(0.85, 1.15))                # farklı pozlama
        img = render(scene, yaw, pitch, a.focal, (720, 960))
        img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        path = os.path.join(a.out, f"{k + 1}.jpg")
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"{path}: yaw {yaw:+.0f}°, eğim {pitch:+.1f}°, parlaklık x{gain:.2f}")
    print(f"Gerçek odak uzaklığı: {a.focal:.0f} px. Denemek için:\n"
          f"  python panorama.py {a.out}/*.jpg -o panorama.jpg")


if __name__ == "__main__":
    main()
