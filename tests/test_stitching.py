"""
Birim ve uçtan uca testler.   Çalıştırma:  python -m pytest -q
"""
import numpy as np
import pytest

from conftest import F_TRUE, K, VIEW
from stitching import Config, stitch
from stitching import blending, camera, crop, features, homography, metrics, ordering


# ------------------------------------------------------------------ Adım 1
@pytest.mark.parametrize("det", features.DETECTORS)
def test_detectors_find_matches(views, det):
    imgs, _ = views
    F = [features.detect(im, det) for im in imgs[:2]]
    assert len(F[0][0]) > 200
    m = features.match(F[0][1], F[1][1], det)
    assert len(m) > 50


def test_ratio_test_is_stricter_with_lower_threshold(views):
    imgs, _ = views
    F = [features.detect(im) for im in imgs[:2]]
    loose = features.match(F[0][1], F[1][1], ratio=0.9)
    strict = features.match(F[0][1], F[1][1], ratio=0.6)
    assert len(strict) < len(loose)


# ------------------------------------------------------------------ Adım 2
def true_H(Ri, Rj):
    Kv = K(F_TRUE, *VIEW)
    H = Kv @ Rj @ Ri.T @ np.linalg.inv(Kv)
    return H / H[2, 2]


def corner_error(H1, H2):
    """İki homografinin görüntü köşelerini taşıdığı noktalar arasındaki en büyük fark (px)."""
    w, h = VIEW
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    proj = lambda H: (np.c_[c, np.ones(4)] @ H.T)[:, :2] / (np.c_[c, np.ones(4)] @ H.T)[:, 2:]
    return float(np.linalg.norm(proj(H1) - proj(H2), axis=1).max())


@pytest.mark.parametrize("method", ["ransac", "magsac"])
def test_homography_recovers_ground_truth(views, method):
    imgs, Rs = views
    F = [features.detect(im) for im in imgs[:2]]
    p = ordering.match_pair(F, 0, 1, "sift", method=method)
    assert p.inlier_ratio > 0.5
    assert corner_error(p.H, true_H(Rs[0], Rs[1])) < 3.0     # köşelerde < 3 px
    assert p.rmse < 1.5


def test_dlt_matches_opencv():
    rng = np.random.default_rng(1)
    H = np.array([[1.1, 0.05, 30], [-0.03, 0.95, -12], [1e-4, -2e-4, 1]])
    p1 = rng.uniform(0, 600, (40, 2))
    ph = np.c_[p1, np.ones(40)] @ H.T
    p2 = ph[:, :2] / ph[:, 2:]
    assert np.allclose(homography.dlt(p1, p2), H, atol=1e-6)


# ------------------------------------------------------------------ Kamera modeli
def test_focal_from_homography(views):
    _, Rs = views
    H = true_H(Rs[0], Rs[1])
    f = camera.focal_from_homography(camera.centered(H, VIEW, VIEW))
    assert f is not None and abs(f - F_TRUE) / F_TRUE < 0.03


def test_bundle_adjustment_reduces_error(views):
    imgs, _ = views
    F = [features.detect(im) for im in imgs]
    pairs = ordering.match_all(F, "sift", [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)])
    get = lambda i, j: ordering.get(pairs, i, j)
    sizes = [VIEW] * 4
    good = [p for p in pairs.values() if p.n_inliers >= 20]
    f0 = F_TRUE * 1.25                                       # bilerek hatalı başlangıç
    R = camera.rotations_from_chain([0, 1, 2, 3], get, f0, sizes, 1)
    R2, f, before, after = camera.bundle_adjust(R, f0, sizes, good, fixed=1)
    assert after < before
    assert after < 1.5
    assert abs(f - F_TRUE) / F_TRUE < 0.05                   # odak düzeltilir


def test_wave_correct_keeps_relative_rotations(views):
    _, Rs = views
    R = {i: r for i, r in enumerate(Rs)}
    W = camera.wave_correct(R)
    for i in range(3):
        assert np.allclose(R[i + 1] @ R[i].T, W[i + 1] @ W[i].T, atol=1e-9)


# ------------------------------------------------------------------ Sıra
def test_auto_order_recovers_shuffled_sequence(views):
    imgs, _ = views
    perm = [2, 0, 3, 1]
    F = [features.detect(imgs[k]) for k in perm]
    pairs = ordering.match_all(F, "sift")
    order, skipped = ordering.find_chain(pairs, 4)
    assert [perm[k] for k in order] == [0, 1, 2, 3]
    assert skipped == []


def test_unrelated_image_is_skipped(views):
    imgs, _ = views
    noise = np.random.default_rng(5).integers(0, 255, imgs[0].shape, dtype=np.uint8)
    F = [features.detect(im) for im in [imgs[0], noise, imgs[1], imgs[2]]]
    order, skipped = ordering.find_chain(ordering.match_all(F, "sift"), 4)
    assert skipped == [1]


# ------------------------------------------------------------------ Birleştirme
def test_gain_compensation_equalizes_overlap():
    a = np.full((100, 200, 3), 120, np.uint8)
    b = np.full((100, 200, 3), 80, np.uint8)
    ma = np.zeros((100, 200), bool); ma[:, :130] = True
    mb = np.zeros((100, 200), bool); mb[:, 70:] = True
    out, gains = blending.gain_compensation([a * ma[..., None], b * mb[..., None]], [ma, mb])
    ov = ma & mb
    # Kazançları 1'e yakın tutan önsel terim nedeniyle fark sıfırlanmaz, ama >%70 azalır
    assert abs(out[0][ov].mean() - out[1][ov].mean()) < 0.3 * 40


def test_largest_rectangle():
    m = np.zeros((50, 80), np.uint8)
    m[10:40, 5:70] = 1
    m[0:10, 30:35] = 1
    x, y, w, h = crop.largest_rectangle(m)
    assert (x, y, w, h) == (5, 10, 65, 30)


def test_ssim_identical_is_one():
    img = np.random.default_rng(0).integers(0, 255, (64, 64)).astype(np.uint8)
    assert metrics.ssim_map(img, img).mean() == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------------------------------ Uçtan uca
@pytest.mark.parametrize("projection", ["cylindrical", "spherical"])
def test_end_to_end_rotation(views, projection):
    imgs, _ = views
    r = stitch(imgs, Config(projection=projection, max_size=800), log=lambda *a: None)
    m = r.metrics
    assert len(r.order) == 4
    assert m["ba_rms_after"] < 1.5
    assert abs(m["focal_final"] - F_TRUE) / F_TRUE < 0.05
    assert np.nanmean([o["ssim"] for o in m["overlap"]]) > 0.85
    assert r.panorama.shape[1] > 1.8 * VIEW[0]              # panorama genişledi
    assert (r.panorama.reshape(-1, 3).sum(1) == 0).mean() < 0.01   # siyah kenar kalmadı


def test_end_to_end_planar_two_images(views):
    imgs, _ = views
    r = stitch(imgs[1:3], Config(projection="planar"), log=lambda *a: None)
    assert np.nanmean([o["ssim"] for o in r.metrics["overlap"]]) > 0.85


def test_end_to_end_auto_order(views):
    imgs, _ = views
    r = stitch([imgs[3], imgs[1], imgs[0], imgs[2]], Config(order="auto", max_size=800),
               log=lambda *a: None)
    assert r.order == [2, 1, 3, 0]


def test_too_few_images_raises(views):
    with pytest.raises(ValueError):
        stitch(views[0][:1])
