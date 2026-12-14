"""
Uçtan uca panorama hattı.

    görüntüler ─► [1] SIFT/ORB/AKAZE tespit + eşleştirme
               ─► [2] RANSAC/MAGSAC ile homografi
               ─► (sıra bulma, odak tahmini, rotasyonlar, demet ayarlaması, dalga düzeltme)
               ─► [3] warp (düzlem / silindir / küre)
               ─► pozlama dengeleme ─► dikiş bulma ─► çok bantlı karıştırma ─► kırpma
"""
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

from . import blending, camera, crop, features, metrics, ordering, visualize, warping


@dataclass
class Config:
    detector: str = "sift"           # sift | orb | akaze
    ratio: float = 0.75              # Lowe oran testi eşiği
    ransac: str = "magsac"           # magsac | ransac
    ransac_thresh: float = 3.0       # piksel
    projection: str = "cylindrical"  # planar | cylindrical | spherical
    bundle_adjust: bool = True
    wave_correct: bool = True
    focal: float = None              # None -> homografilerden otomatik
    exposure: bool = True
    seam: str = "dp"                 # dp | voronoi
    blend: str = "multiband"         # multiband | feather | none
    bands: int = 6
    order: str = "given"             # given | auto
    crop: bool = True
    max_size: int = 1600
    debug: bool = False

    def as_dict(self):
        return asdict(self)


@dataclass
class Result:
    panorama: np.ndarray
    uncropped: np.ndarray
    valid: np.ndarray
    order: list
    skipped: list
    metrics: dict = field(default_factory=dict)
    debug: dict = field(default_factory=dict)


def load_images(paths, max_size):
    out = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(p)
        out.append(prepare(img, max_size))
    return out


def prepare(img, max_size):
    s = max_size / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def stitch(images, cfg=None, names=None, log=print):
    cfg = cfg or Config()
    images = [prepare(im, cfg.max_size) for im in images]
    n = len(images)
    if n < 2:
        raise ValueError("En az 2 görüntü gerekli.")
    names = names or [f"görüntü {i + 1}" for i in range(n)]
    sizes = [(im.shape[1], im.shape[0]) for im in images]
    T = metrics.Timer()
    M = {"config": cfg.as_dict(), "n_input": n}
    dbg = {}

    # ---- [1] Anahtar nokta tespiti --------------------------------------------------
    with T("1. Anahtar nokta tespiti"):
        feats = [features.detect(im, cfg.detector) for im in images]
    M["keypoints"] = [len(k) for k, _ in feats]

    # ---- [1-2] Eşleştirme + homografi ----------------------------------------------
    kw = dict(ratio=cfg.ratio, method=cfg.ransac, thresh=cfg.ransac_thresh)
    with T("2. Eşleştirme + homografi"):
        if cfg.order == "auto" and n > 2:
            pairs = ordering.match_all(feats, cfg.detector, **kw)
            order, skipped = ordering.find_chain(pairs, n)
        else:
            order, skipped = list(range(n)), []
            pairs = ordering.match_all(feats, cfg.detector, [(i, i + 1) for i in range(n - 1)], **kw)
    if len(order) < 2:
        raise RuntimeError("Görüntüler arasında yeterli eşleşme bulunamadı.")
    get = lambda i, j: ordering.get(pairs, i, j)
    chain = []
    for a, b in zip(order[:-1], order[1:]):
        p = get(a, b)
        if p is None or p.H is None or p.n_inliers < 10:
            raise RuntimeError(f"{names[a]} ile {names[b]} arasında yeterli eşleşme yok "
                               f"({0 if p is None else p.n_inliers} inlier). Sırayı kontrol edin "
                               "ya da --order auto kullanın.")
        chain.append(p)
    M["order"] = [names[i] for i in order]
    M["skipped"] = [names[i] for i in skipped]
    M["pairs"] = [dict(pair=f"{names[p.i]} → {names[p.j]}", keypoints=(M["keypoints"][p.i], M["keypoints"][p.j]),
                       matches=len(p.matches), inliers=p.n_inliers, inlier_ratio=p.inlier_ratio,
                       rmse=p.rmse, seconds=p.seconds, H=p.H.tolist()) for p in chain]
    for p in chain:
        log(f"[{names[p.i]} → {names[p.j]}] eşleşme: {len(p.matches)}, inlier: {p.n_inliers} "
            f"(%{100 * p.inlier_ratio:.0f}), RMSE: {p.rmse:.2f} px")

    ref = len(order) // 2

    # ---- [3] Hizalama / warp -------------------------------------------------------
    if cfg.projection == "planar":
        with T("3. Warp"):
            Hs = warping.chain_homographies(order, get, ref)
            warped = warping.warp_planar(images, Hs, order)
        M["homographies_to_ref"] = {names[i]: Hs[i].tolist() for i in order}
    else:
        with T("3a. Kamera modeli (odak, rotasyon, BA)"):
            default_f = 26 / 36 * max(max(s) for s in sizes)
            good = [p for p in pairs.values() if p.H is not None and p.n_inliers >= 20
                    and p.i in order and p.j in order]
            ba_pairs = good or chain
            if cfg.focal:
                f, f_ok = cfg.focal, True
            else:
                f_est, f_ok, f_all = camera.estimate_focal(good, sizes, default_f)
                maxdim = max(max(s) for s in sizes)
                cands = sorted(set([f_est, default_f] + list(f_all) +
                                   list(np.linspace(0.4, 1.6, 13) * maxdim)))
                f = camera.best_initial_focal(cands, order, get, sizes, ba_pairs, ref)
            M["focal_initial"] = f
            M["focal_estimated"] = f_ok
            R = camera.rotations_from_chain(order, get, f, sizes, ref)
            if cfg.bundle_adjust:
                R, f, before, after = camera.bundle_adjust(R, f, sizes, ba_pairs, fixed=order[ref])
            else:
                before = after = camera.reprojection_stats(R, f, sizes, ba_pairs)[0]
            M["ba_rms_before"], M["ba_rms_after"], M["focal_final"] = before, after, f
            log(f"Odak: başlangıç {M['focal_initial']:.0f} px "
                f"({'homografi tahmini' if f_ok else 'varsayılan'}), son {f:.0f} px | "
                f"yeniden izdüşüm hatası (RMS): {before:.2f} → {after:.2f} px")
            if cfg.wave_correct and len(order) >= 2:
                R = camera.wave_correct(R)
        with T("3b. Warp"):
            warped = warping.warp_rotation(images, R, f, order, cfg.projection)

    size = warping.canvas_size(warped)
    imgs, masks = blending.to_canvas(warped, size)
    adj = [(k, k + 1) for k in range(len(order) - 1)]

    # ---- Pozlama dengeleme --------------------------------------------------------
    with T("4. Pozlama dengeleme"):
        raw_imgs = imgs
        if cfg.exposure:
            imgs, gains = blending.gain_compensation(imgs, masks)
            M["gains"] = {names[order[k]]: g.round(3).tolist() for k, g in enumerate(gains)}

    q = metrics.overlap_quality(imgs, masks, adj)
    M["overlap"] = [dict(pair=f"{names[order[i]]} ↔ {names[order[j]]}", ssim=s, psnr=p, pixels=c)
                    for i, j, s, p, c in q]

    # ---- Dikiş + karıştırma -------------------------------------------------------
    with T("5. Dikiş bulma"):
        label = blending.find_seams(imgs, masks) if cfg.seam == "dp" else blending.voronoi_labels(masks)
    with T("6. Karıştırma"):
        if cfg.blend == "multiband":
            pano = blending.multiband_blend(imgs, masks, label, cfg.bands)
        elif cfg.blend == "feather":
            pano = blending.feather_blend(imgs, masks)
        else:
            pano = blending.hard_blend(imgs, label)
    valid = label >= 0
    M["seam_step"] = metrics.seam_step(pano, label)

    with T("7. Kırpma"):
        if cfg.crop:
            final, rect = crop.auto_crop(pano, valid)
        else:
            final, rect = pano, (0, 0, pano.shape[1], pano.shape[0])
    M["size_uncropped"] = (pano.shape[1], pano.shape[0])
    M["size"] = (final.shape[1], final.shape[0])
    M["crop_rect"] = rect
    M["times"] = T.times
    M["total_seconds"] = sum(T.times.values())

    if cfg.debug:
        for k in order:
            dbg[f"anahtar_noktalar_{k + 1}"] = visualize.keypoints(images[k], feats[k][0])
        for p in chain:
            dbg[f"eslesmeler_{p.i + 1}_{p.j + 1}"] = visualize.matches_inout(
                images[p.i], images[p.j], p.p1, p.p2, p.inliers)
        dbg["dikis_haritasi"] = visualize.seam_overlay(pano, label)
        dbg["pozlama_once"] = blending.hard_blend(raw_imgs, label)
        dbg["pozlama_sonra"] = blending.hard_blend(imgs, label)
        dbg["kirpilmamis"] = pano

    return Result(final, pano, valid, order, skipped, M, dbg)
