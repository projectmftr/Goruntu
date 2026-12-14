"""
Rotasyon tabanlı kamera modeli: odak uzaklığı tahmini, homografiden rotasyon,
demet ayarlaması (bundle adjustment) ve dalga düzeltme.

Kamera kendi optik merkezi etrafında döndüğünde iki görüntü arasındaki homografi

    H_ij = K_j · R_j · R_i^T · K_i^{-1}

biçimindedir (K: iç parametre matrisi, R: dünya->kamera rotasyonu).
Bu ilişki sayesinde ödevde hesaplanan homografilerden her fotoğrafın 3B
yönelimi ve kameranın odak uzaklığı elde edilir (Szeliski & Shum, 1997;
Brown & Lowe, 2007).
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def K_matrix(f, w, h):
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)


def centered(H, size_i, size_j):
    """Piksel homografisini görüntü merkezli koordinatlara çevirir."""
    wi, hi = size_i
    wj, hj = size_j
    Ti = np.array([[1, 0, wi / 2], [0, 1, hi / 2], [0, 0, 1]], float)
    Tj = np.array([[1, 0, -wj / 2], [0, 1, -hj / 2], [0, 0, 1]], float)
    Hc = Tj @ H @ Ti
    return Hc / Hc[2, 2]


def focal_from_homography(Hc):
    """
    Shum & Szeliski (2000) yöntemi: saf dönme varsayımı altında, merkezli
    homografinin elemanlarından iki görüntünün odak uzaklıkları çözülür.
    Başarısızsa None döner.
    """
    h = Hc.ravel()

    def solve(d1, d2, v1, v2):
        if v1 < v2:
            v1, v2, d1, d2 = v2, v1, d2, d1
        if v1 > 0 and v2 > 0:
            return np.sqrt(v1 if abs(d1) > abs(d2) else v2)
        if v1 > 0:
            return np.sqrt(v1)
        return None

    f1 = f0 = None
    d1, d2 = h[6] * h[7], (h[7] - h[6]) * (h[7] + h[6])
    if d1 != 0 and d2 != 0:
        f1 = solve(d1, d2, -(h[0] * h[1] + h[3] * h[4]) / d1,
                   (h[0] ** 2 + h[3] ** 2 - h[1] ** 2 - h[4] ** 2) / d2)
    d1 = h[0] * h[3] + h[1] * h[4]
    d2 = h[0] ** 2 + h[1] ** 2 - h[3] ** 2 - h[4] ** 2
    if d1 != 0 and d2 != 0:
        f0 = solve(d1, d2, -h[2] * h[5] / d1, (h[5] ** 2 - h[2] ** 2) / d2)
    if f0 is None or f1 is None:
        return None
    return float(np.sqrt(f0 * f1))


def estimate_focal(pair_list, sizes, default):
    """Tüm güvenilir çiftlerden odak tahmini; medyan alınır. Makul aralık dışındaysa varsayılan."""
    vals = []
    for p in pair_list:
        f = focal_from_homography(centered(p.H, sizes[p.i], sizes[p.j]))
        if f is not None:
            vals.append(f)
    maxdim = max(max(s) for s in sizes)
    vals = [v for v in vals if 0.3 * maxdim < v < 4 * maxdim]
    if not vals:
        return default, False, []
    return float(np.median(vals)), True, vals


def nearest_rotation(M):
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = -R
    return R


def rotations_from_chain(order, pairs_get, f, sizes, ref):
    """
    Zincir boyunca R_j = (K_j^{-1} H_ij K_i) · R_i  ile rotasyonları başlatır.
    order: zincirdeki görüntü indeksleri (soldan sağa), ref: referans görüntü konumu.
    """
    R = {order[ref]: np.eye(3)}
    for direction in (1, -1):
        k = ref
        while 0 <= k + direction < len(order):
            i, j = order[k], order[k + direction]
            p = pairs_get(i, j)
            Ki, Kj = K_matrix(f, *sizes[i]), K_matrix(f, *sizes[j])
            Rrel = nearest_rotation(np.linalg.inv(Kj) @ p.H @ Ki)
            R[j] = Rrel @ R[i]
            k += direction
    return R


def _hom(pts):
    return np.c_[pts, np.ones(len(pts))]


def ba_residuals(R, f, sizes, pair_list, max_pts=200):
    """
    Yeniden izdüşüm hatası (Brown & Lowe, 2007, denklem 14): i görüntüsündeki nokta
    p_i, j görüntüsüne  p_ij = K_j R_j R_i^T K_i^{-1} p_i  ile taşınır ve gerçek
    karşılığı p_j'den farkı alınır. Simetrik olması için j -> i yönü de eklenir.
    """
    res = []
    for p in pair_list:
        a, b = p.p1[p.inliers][:max_pts], p.p2[p.inliers][:max_pts]
        Ki, Kj = K_matrix(f, *sizes[p.i]), K_matrix(f, *sizes[p.j])
        Hij = Kj @ R[p.j] @ R[p.i].T @ np.linalg.inv(Ki)
        for src, dst, H in ((a, b, Hij), (b, a, np.linalg.inv(Hij))):
            X = _hom(src) @ H.T
            z = np.where(np.abs(X[:, 2:]) < 1e-9, 1e-9, X[:, 2:])
            res.append(X[:, :2] / z - dst)
    return np.vstack(res) if res else np.zeros((0, 2))


def reprojection_stats(R, f, sizes, pair_list):
    e = np.linalg.norm(ba_residuals(R, f, sizes, pair_list), axis=1)
    return (float(np.sqrt(np.mean(e ** 2))), float(np.median(e))) if len(e) else (0.0, 0.0)


def best_initial_focal(candidates, order, pairs_get, sizes, pair_list, ref):
    """Aday odak değerleri arasından başlangıç yeniden izdüşüm hatası en küçük olanı seçer."""
    best = None
    for f in candidates:
        R = rotations_from_chain(order, pairs_get, f, sizes, ref)
        med = reprojection_stats(R, f, sizes, pair_list)[1]
        if best is None or med < best[1]:
            best = (f, med)
    return best[0]


def bundle_adjust(R0, f0, sizes, pair_list, fixed, max_pts=200):
    """
    Demet ayarlaması: tüm kamera rotasyonları ve ortak odak uzaklığı, tüm çiftlerdeki
    inlier eşleşmelerin yeniden izdüşüm hatasını en aza indirecek şekilde birlikte
    optimize edilir (doğrusal olmayan en küçük kareler, Huber kaybı). Zincir boyunca
    biriken hata böylece tüm görüntülere dağıtılır; odak uzaklığı da düzeltilir.
    """
    ids = sorted(R0)
    free = [i for i in ids if i != fixed]
    maxdim = max(max(s) for s in sizes)

    def unpack(x):
        R = {fixed: R0[fixed]}
        for k, i in enumerate(free):
            R[i] = Rotation.from_rotvec(x[3 * k:3 * k + 3]).as_matrix()
        return R, float(np.exp(x[-1]))

    x0 = np.r_[np.concatenate([Rotation.from_matrix(R0[i]).as_rotvec() for i in free]) if free else [],
               np.log(f0)]
    lo = np.r_[np.full(3 * len(free), -np.inf), np.log(0.2 * maxdim)]
    hi = np.r_[np.full(3 * len(free), np.inf), np.log(5 * maxdim)]
    x0[-1] = np.clip(x0[-1], lo[-1] + 1e-6, hi[-1] - 1e-6)

    def fun(x):
        R, f = unpack(x)
        return ba_residuals(R, f, sizes, pair_list, max_pts).ravel()

    before = reprojection_stats(*unpack(x0), sizes, pair_list)[0]
    sol = least_squares(fun, x0, bounds=(lo, hi), loss="huber", f_scale=2.0, max_nfev=300)
    R, f = unpack(sol.x)
    after = reprojection_stats(R, f, sizes, pair_list)[0]
    return R, f, before, after


def wave_correct(R):
    """
    Dalga düzeltme (Brown & Lowe, 2007, bölüm 5.1): Kameralar yatayda döndürüldüyse
    tüm kamera x-eksenleri aynı düzlemde olmalıdır. Bu düzlemin normali "yukarı"
    yön kabul edilir ve tüm rotasyonlar dünya ufku yatay olacak şekilde döndürülür.
    Panoramadaki dalgalı/eğri görünüm böylece giderilir.
    """
    ids = sorted(R)
    X = sum(np.outer(R[i][0], R[i][0]) for i in ids)
    w, V = np.linalg.eigh(X)
    up = V[:, 0]
    if up @ sum(R[i][1] for i in ids) < 0:
        up = -up
    z = sum(R[i][2] for i in ids)
    x_axis = np.cross(up, z)
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(x_axis, up)
    G = np.vstack([x_axis, up, z_axis])          # eski dünya -> yeni dünya
    return {i: R[i] @ G.T for i in ids}
