"""
Deneyler: rapordaki tüm tablo ve şekilleri üretir.

    python evaluate.py                    # veri/ altındaki tüm setler
    python evaluate.py --sets ornek       # yalnızca belirtilen setler
    python evaluate.py --quick            # yalnızca ilk set (hızlı)

Her set, veri/ altında bir klasördür (fotoğraflar soldan sağa sıralı adlandırılmalı:
1.jpg, 2.jpg, ...). Örnek veri için önce:  python ornek_veri.py

Çıktılar: sonuc/deneyler/  (sonuclar.json, tablolar.md, sekil_*.jpg)
"""
import argparse
import glob
import json
import os
import re
import time

import cv2
import numpy as np

from stitching import Config, load_images, stitch
from stitching import features, ordering, visualize

OUT = "sonuc/deneyler"


def natural_key(path):
    """'10.jpg' dosyasını '9.jpg'den sonra sıralar."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(path))]


def run(images, names, **kw):
    cfg = Config(**kw)
    try:
        t = time.perf_counter()
        r = stitch(images, cfg, names, log=lambda *a: None)
        r.metrics["wall"] = time.perf_counter() - t
        return r
    except Exception as e:  # deneyde başarısızlık da bir sonuçtur
        return str(e)


def summary(r):
    if isinstance(r, str):
        return dict(ok=False, hata=r[:120])
    m = r.metrics
    p = m["pairs"]
    ov = [o["ssim"] for o in m["overlap"] if o["ssim"] == o["ssim"]]
    return dict(
        ok=True,
        anahtar_nokta=float(np.mean(m["keypoints"])),
        eslesme=float(np.mean([x["matches"] for x in p])),
        inlier=float(np.mean([x["inliers"] for x in p])),
        inlier_orani=float(np.mean([x["inlier_ratio"] for x in p])),
        h_rmse=float(np.mean([x["rmse"] for x in p])),
        ba_rmse=m.get("ba_rms_after", float("nan")),
        odak=m.get("focal_final", float("nan")),
        ssim=float(np.mean(ov)) if ov else float("nan"),
        dikis_sicramasi=m["seam_step"],
        tespit_sn=m["times"].get("1. Anahtar nokta tespiti", 0),
        eslestirme_sn=m["times"].get("2. Eşleştirme + homografi", 0),
        toplam_sn=m["wall"],
        boyut=f"{m['size'][0]}x{m['size'][1]}",
        korunan_alan=m["size"][0] * m["size"][1] / max(int(r.valid.sum()), 1),
        kullanilan=f"{len(m['order'])}/{m['n_input']}",
    )


def table(rows, cols, title):
    head = "| " + " | ".join(c for c, _ in cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for r in rows:
        cells = []
        for _, key in cols:
            v = r.get(key, "")
            cells.append(f"{v:.3f}" if isinstance(v, float) and abs(v) < 10 else
                         f"{v:.1f}" if isinstance(v, float) else str(v))
        body += "| " + " | ".join(cells) + " |\n"
    return f"### {title}\n\n{head}{body}\n"


def save(name, img):
    cv2.imwrite(os.path.join(OUT, name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def failed_tile(text, h=500, w=700):
    t = np.full((h, w, 3), 235, np.uint8)
    cv2.putText(t, text, (30, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 40, 200), 2, cv2.LINE_AA)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sets", nargs="*", help="veri/ altındaki set klasörleri (varsayılan: hepsi)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    sets = a.sets or sorted(os.path.basename(d) for d in glob.glob("veri/*") if os.path.isdir(d))
    if not sets:
        raise SystemExit("veri/ altında hiç set yok. Önce 'python ornek_veri.py' çalıştırın "
                         "ya da veri/<set_adı>/ klasörüne fotoğraflarınızı koyun.")
    if a.quick:
        sets = sets[:1]
    data = {}
    for s in sets:
        paths = sorted([p for ext in ("jpg", "jpeg", "png", "JPG", "JPEG", "PNG")
                        for p in glob.glob(f"veri/{s}/*.{ext}")], key=natural_key)
        data[s] = (load_images(paths, 1600), [os.path.basename(p) for p in paths])
    results, md = {}, "# Deney sonuçları\n\n"

    # ---------------------------------------------------------------- 1) Dedektörler
    print("1) Dedektör karşılaştırması")
    rows, tiles = [], []
    for s in sets:
        for det in ("sift", "orb", "akaze"):
            r = run(*data[s], detector=det)
            row = dict(set=s, dedektor=det.upper(), **summary(r))
            rows.append(row)
            print("  ", s, det, row.get("inlier"), row.get("ssim"), row.get("toplam_sn"))
            if s == sets[0]:
                tiles.append(visualize.labeled(r.panorama, det.upper(), 420) if not isinstance(r, str)
                             else visualize.labeled(failed_tile("Basarisiz"), det.upper(), 420))
    results["dedektor"] = rows
    md += table(rows, [("Set", "set"), ("Dedektör", "dedektor"), ("Ort. anahtar nokta", "anahtar_nokta"),
                       ("Ort. eşleşme", "eslesme"), ("Ort. inlier", "inlier"), ("Inlier oranı", "inlier_orani"),
                       ("H RMSE (px)", "h_rmse"), ("BA RMSE (px)", "ba_rmse"), ("SSIM", "ssim"),
                       ("Tespit (sn)", "tespit_sn"), ("Eşleştirme (sn)", "eslestirme_sn"),
                       ("Toplam (sn)", "toplam_sn")], "Tablo 1 — Dedektör karşılaştırması")
    save("sekil_dedektor_panorama.jpg", visualize.grid(tiles, 3))

    # Eşleşme görselleri (aynı çift, üç dedektör)
    imgs, _ = data[sets[0]]
    tiles = []
    for det in ("sift", "orb", "akaze"):
        F = [features.detect(im, det) for im in imgs[:2]]
        p = ordering.match_pair(F, 0, 1, det)
        vis = visualize.matches_inout(imgs[0], imgs[1], p.p1, p.p2, p.inliers, max_size=1100)
        tiles.append(visualize.labeled(vis, f"{det.upper()}: {len(p.matches)} eslesme, "
                                            f"{p.n_inliers} inlier", 560))
    save("sekil_dedektor_eslesme.jpg", visualize.grid(tiles, 3))

    # ---------------------------------------------------------------- 2) Lowe oranı
    print("2) Oran testi eşiği")
    rows = []
    for ratio in (0.6, 0.7, 0.75, 0.8, 0.9):
        r = run(*data[sets[0]], ratio=ratio)
        rows.append(dict(oran=ratio, **summary(r)))
    results["oran"] = rows
    md += table(rows, [("Oran eşiği", "oran"), ("Ort. eşleşme", "eslesme"), ("Ort. inlier", "inlier"),
                       ("Inlier oranı", "inlier_orani"), ("H RMSE (px)", "h_rmse"), ("SSIM", "ssim")],
                f"Tablo 2 — Lowe oran testi eşiğinin etkisi ({sets[0]}, SIFT)")

    # ---------------------------------------------------------------- 3) RANSAC vs MAGSAC
    print("3) RANSAC / MAGSAC")
    rows = []
    for s in sets:
        for meth in ("ransac", "magsac"):
            r = run(*data[s], ransac=meth)
            rows.append(dict(set=s, yontem=meth.upper(), **summary(r)))
    results["ransac"] = rows
    md += table(rows, [("Set", "set"), ("Yöntem", "yontem"), ("Ort. inlier", "inlier"),
                       ("Inlier oranı", "inlier_orani"), ("H RMSE (px)", "h_rmse"), ("SSIM", "ssim"),
                       ("Eşleştirme (sn)", "eslestirme_sn")], "Tablo 3 — RANSAC ve MAGSAC")

    # ---------------------------------------------------------------- 4) İzdüşüm
    print("4) İzdüşüm yüzeyi")
    rows, tiles = [], []
    for s in sets:
        for proj in ("planar", "cylindrical", "spherical"):
            r = run(*data[s], projection=proj)
            row = dict(set=s, izdusum=proj, **summary(r))
            if not isinstance(r, str):
                row["kirpilmamis"] = "x".join(map(str, r.metrics["size_uncropped"]))
            rows.append(row)
            print("  ", s, proj, row["ok"])
            if s == sets[0]:
                lab = {"planar": "Duzlemsel", "cylindrical": "Silindirik", "spherical": "Kuresel"}[proj]
                tiles.append(visualize.labeled(visualize.resize_max(r.uncropped, 1400), lab, 380)
                             if not isinstance(r, str) else visualize.labeled(failed_tile("Basarisiz"), lab, 380))
    results["izdusum"] = rows
    md += table(rows, [("Set", "set"), ("İzdüşüm", "izdusum"), ("Başarılı", "ok"),
                       ("Kırpılmamış boyut", "kirpilmamis"), ("Son boyut", "boyut"), ("SSIM", "ssim"),
                       ("Toplam (sn)", "toplam_sn")], "Tablo 4 — İzdüşüm yüzeyinin etkisi")
    save("sekil_izdusum.jpg", visualize.grid(tiles, 3 if len(tiles) == 3 else 1))

    # ---------------------------------------------------------------- 5) Ablasyon
    print("5) Ablasyon")
    variants = [
        ("Tam sistem", {}),
        ("BA yok", dict(bundle_adjust=False)),
        ("Dalga düzeltme yok", dict(wave_correct=False)),
        ("Pozlama dengeleme yok", dict(exposure=False)),
        ("Dikiş bulma yok (Voronoi)", dict(seam="voronoi")),
        ("Ağırlıklı ortalama (feather)", dict(blend="feather")),
        ("Karıştırma yok", dict(blend="none")),
    ]
    rows = []
    asc = lambda t: t.translate(str.maketrans("ıştüöğçİŞÜÖĞÇ", "istuogcISUOGC"))
    for s in sets:
        outs = {}
        for name, kw in variants:
            r = run(*data[s], **kw)
            rows.append(dict(set=s, varyant=name, **summary(r)))
            outs[name] = r
        if s == sets[0]:
            # Birleştirme varyantları aynı geometriyi paylaşır: aynı bölgeyi yakından göster
            full = outs["Tam sistem"]
            H, W = full.uncropped.shape[:2]
            y0, y1, x0, x1 = int(H * 0.50), int(H * 0.92), int(W * 0.18), int(W * 0.62)
            zoom = []
            for name in ("Tam sistem", "Pozlama dengeleme yok", "Dikiş bulma yok (Voronoi)",
                         "Ağırlıklı ortalama (feather)", "Karıştırma yok"):
                u = outs[name].uncropped
                zoom.append(visualize.labeled(u[y0:y1, x0:x1], asc(name), 330))
            save("sekil_ablasyon_birlestirme.jpg", visualize.grid(zoom, 3))
        if s == sets[-1]:
            # Geometri varyantları: kırpılmamış panoramalar
            tiles = [visualize.labeled(visualize.resize_max(outs[n].uncropped, 1500), asc(n), 330)
                     for n in ("Tam sistem", "BA yok", "Dalga düzeltme yok")
                     if not isinstance(outs[n], str)]
            save("sekil_ablasyon_geometri.jpg", visualize.grid(tiles, 1))
    results["ablasyon"] = rows
    md += table(rows, [("Set", "set"), ("Varyant", "varyant"), ("BA RMSE (px)", "ba_rmse"),
                       ("SSIM", "ssim"), ("Dikiş sıçraması", "dikis_sicramasi"),
                       ("Korunan alan", "korunan_alan"), ("Toplam (sn)", "toplam_sn")],
                "Tablo 5 — Ablasyon çalışması")

    # ---------------------------------------------------------------- 6) OpenCV Stitcher
    print("6) cv2.Stitcher karşılaştırması")
    rows, tiles = [], []
    for s in sets:
        imgs, names = data[s]
        ours = run(imgs, names)
        t = time.perf_counter()
        st = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
        status, pano = st.stitch(imgs)
        dt = time.perf_counter() - t
        ok = status == cv2.Stitcher_OK
        so = summary(ours)
        rows.append(dict(set=s, yontem="Bu çalışma", ok=so["ok"], toplam_sn=so.get("toplam_sn", float("nan")),
                         boyut=so.get("boyut", "-"), kullanilan=so.get("kullanilan", "-")))
        used = len(st.component()) if ok else 0
        rows.append(dict(set=s, yontem="OpenCV Stitcher", ok=ok, toplam_sn=dt,
                         boyut=f"{pano.shape[1]}x{pano.shape[0]}" if ok else f"durum={status}",
                         kullanilan=f"{used}/{len(imgs)}"))
        print("  ", s, "stitcher", ok, f"{dt:.1f}s")
        h = 360
        left = visualize.labeled(ours.panorama, f"{s} - Bu calisma ({len(ours.order)}/{len(imgs)})", h) \
            if not isinstance(ours, str) else visualize.labeled(failed_tile("Basarisiz"), f"{s} - Bu calisma", h)
        right = visualize.labeled(pano, f"OpenCV ({len(st.component())}/{len(imgs)})", h) if ok \
            else visualize.labeled(failed_tile(f"durum {status}"), "OpenCV", h)
        tiles.append(np.hstack([left, np.full((left.shape[0], 16, 3), 255, np.uint8), right]))
    results["stitcher"] = rows
    md += table(rows, [("Set", "set"), ("Yöntem", "yontem"), ("Başarılı", "ok"), ("Kullanılan fotoğraf", "kullanilan"),
                       ("Boyut", "boyut"), ("Süre (sn)", "toplam_sn")], "Tablo 6 — OpenCV Stitcher ile karşılaştırma")
    save("sekil_stitcher.jpg", visualize.grid(tiles, 1))

    with open(os.path.join(OUT, "sonuclar.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)
    with open(os.path.join(OUT, "tablolar.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("Bitti:", OUT)


if __name__ == "__main__":
    main()
