"""
Proje 12 — Temel Görüntü Birleştirme (Image Stitching) komut satırı aracı.

Örnekler:
    python panorama.py veri/set3/*.jpg -o sonuc/panorama.jpg
    python panorama.py veri/set9/*.jpg --order auto --debug sonuc/debug
    python panorama.py a.jpg b.jpg --detector orb --projection planar
"""
import argparse
import glob
import json
import os
import re

import cv2

from stitching import Config, load_images, stitch


def main():
    ap = argparse.ArgumentParser(description="SIFT/ORB/AKAZE + homografi ile panorama")
    ap.add_argument("images", nargs="+", help="Görüntüler (soldan sağa; sıra bilinmiyorsa --order auto)")
    ap.add_argument("-o", "--output", default="panorama.jpg")
    ap.add_argument("--detector", choices=["sift", "orb", "akaze"], default="sift")
    ap.add_argument("--ratio", type=float, default=0.75, help="Lowe oran testi eşiği")
    ap.add_argument("--ransac", choices=["magsac", "ransac"], default="magsac")
    ap.add_argument("--thresh", type=float, default=3.0, help="RANSAC yeniden izdüşüm eşiği (px)")
    ap.add_argument("--projection", choices=["planar", "cylindrical", "spherical"], default="cylindrical")
    ap.add_argument("--focal", type=float, help="Odak uzaklığı (px). Verilmezse homografilerden tahmin edilir")
    ap.add_argument("--no-ba", action="store_true", help="Demet ayarlamasını kapat")
    ap.add_argument("--no-wave", action="store_true", help="Dalga düzeltmeyi kapat")
    ap.add_argument("--no-exposure", action="store_true", help="Pozlama dengelemeyi kapat")
    ap.add_argument("--seam", choices=["dp", "voronoi"], default="dp")
    ap.add_argument("--blend", choices=["multiband", "feather", "none"], default="multiband")
    ap.add_argument("--order", choices=["given", "auto"], default="given")
    ap.add_argument("--max-size", type=int, default=1600, help="Uzun kenar (px)")
    ap.add_argument("--no-crop", action="store_true")
    ap.add_argument("--debug", metavar="KLASÖR", help="Ara adım görsellerini ve metrikleri bu klasöre kaydet")
    a = ap.parse_args()

    cfg = Config(detector=a.detector, ratio=a.ratio, ransac=a.ransac, ransac_thresh=a.thresh,
                 projection=a.projection, focal=a.focal, bundle_adjust=not a.no_ba,
                 wave_correct=not a.no_wave, exposure=not a.no_exposure, seam=a.seam,
                 blend=a.blend, order=a.order, max_size=a.max_size, crop=not a.no_crop,
                 debug=bool(a.debug))
    # Windows PowerShell/cmd "*.jpg" ifadesini açmaz; joker karakterleri burada açıyoruz
    natural = lambda p: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(p))]
    paths = []
    for p in a.images:
        paths += sorted(glob.glob(p), key=natural) if any(c in p for c in "*?[") else [p]
    if len(paths) < 2:
        ap.error(f"En az 2 görüntü gerekli (bulunan: {len(paths)}).")
    a.images = paths
    names = [os.path.basename(p) for p in a.images]
    res = stitch(load_images(a.images, cfg.max_size), cfg, names)

    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    cv2.imwrite(a.output, res.panorama, [cv2.IMWRITE_JPEG_QUALITY, 95])
    m = res.metrics
    if m["skipped"]:
        print("Eşleşmediği için atlanan:", ", ".join(m["skipped"]))
    print("Sıra:", " → ".join(m["order"]))
    print("Örtüşme SSIM:", ", ".join(f"{o['ssim']:.3f}" for o in m["overlap"]))
    print(f"Panorama kaydedildi: {a.output} ({m['size'][0]}x{m['size'][1]}), "
          f"toplam süre {m['total_seconds']:.1f} sn")

    if a.debug:
        os.makedirs(a.debug, exist_ok=True)
        for k, img in res.debug.items():
            cv2.imwrite(os.path.join(a.debug, k + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        with open(os.path.join(a.debug, "metrikler.json"), "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2, default=float)
        print("Ara adımlar ve metrikler:", a.debug)


if __name__ == "__main__":
    main()
