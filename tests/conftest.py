"""
Sentetik test verisi: dokulu düz bir sahne, kendi merkezi etrafında dönen sanal
bir kamerayla bilinen açılardan "fotoğraflanır". Böylece gerçek homografi, odak
uzaklığı ve sıra kesin olarak bilinir.
"""
import os
import sys

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

F_TRUE = 520.0
VIEW = (480, 640)  # (genişlik, yükseklik)


def make_scene(w=2600, h=1500, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 190, np.uint8)
    for _ in range(1500):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        t = rng.integers(0, 3)
        if t == 0:
            cv2.circle(img, (x, y), int(rng.integers(4, 30)), c, -1, cv2.LINE_AA)
        elif t == 1:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(6, 50)), y + int(rng.integers(6, 50))), c, -1)
        else:
            cv2.putText(img, "CV", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, c, 2, cv2.LINE_AA)
    return img


def K(f, w, h):
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)


def rot(yaw_deg, pitch_deg=0.0):
    return Rotation.from_euler("yx", [yaw_deg, pitch_deg], degrees=True).as_matrix()


def render(scene, R, f=F_TRUE, size=VIEW, scene_f=900.0):
    """Dünya->kamera rotasyonu R olan kameranın, z=1 düzlemindeki sahneyi görüntüsü."""
    w, h = size
    sh, sw = scene.shape[:2]
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rays = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones_like(u)], -1) @ R   # R^T · ray
    X = rays[..., 0] / rays[..., 2]
    Y = rays[..., 1] / rays[..., 2]
    mx = (scene_f * X + sw / 2).astype(np.float32)
    my = (scene_f * Y + sh / 2).astype(np.float32)
    return cv2.remap(scene, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


@pytest.fixture(scope="session")
def scene():
    return make_scene()


@pytest.fixture(scope="session")
def views(scene):
    """Soldan sağa 4 görüntü, 22° aralıklarla; hafif eğim ve parlaklık farkı ile.
    (Pozitif yaw kamerayı sola çevirir; bu yüzden ilk görüntü en soldaki.)"""
    yaws = [33, 11, -11, -33]
    pitches = [1.5, -1.0, 0.5, -1.5]
    gains = [1.0, 0.85, 1.1, 0.95]
    imgs, Rs = [], []
    for y, p, g in zip(yaws, pitches, gains):
        R = rot(y, p)
        img = render(scene, R)
        imgs.append(np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8))
        Rs.append(R)
    return imgs, Rs
