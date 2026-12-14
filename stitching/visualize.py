"""Rapor ve arayüz için ara adım görselleri."""
import cv2
import numpy as np

PALETTE = [(66, 133, 244), (52, 168, 83), (251, 188, 5), (234, 67, 53), (171, 71, 188),
           (0, 172, 193), (255, 112, 67), (158, 157, 36), (92, 107, 192), (240, 98, 146)]


def resize_max(img, m):
    s = m / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def keypoints(img, kps, max_size=900):
    vis = cv2.drawKeypoints(img, kps, None, color=(0, 255, 0),
                            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    return resize_max(vis, max_size)


def matches_inout(img1, img2, p1, p2, inliers, max_lines=150, max_size=1600):
    """Yan yana iki görüntü; yeşil: RANSAC inlier, kırmızı: elenen (outlier) eşleşmeler."""
    h = max(img1.shape[0], img2.shape[0])
    pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    canvas = np.hstack([pad(img1), pad(img2)])
    off = img1.shape[1]
    rng = np.random.default_rng(0)
    idx_in = np.where(inliers)[0]
    idx_out = np.where(~inliers)[0]
    idx_in = rng.choice(idx_in, min(len(idx_in), max_lines), replace=False) if len(idx_in) else idx_in
    idx_out = rng.choice(idx_out, min(len(idx_out), max_lines // 2), replace=False) if len(idx_out) else idx_out
    for idx, col in ((idx_out, (40, 40, 230)), (idx_in, (60, 200, 60))):
        for k in idx:
            a = tuple(int(v) for v in p1[k])
            b = (int(p2[k][0] + off), int(p2[k][1]))
            cv2.line(canvas, a, b, col, 2, cv2.LINE_AA)
            cv2.circle(canvas, a, 5, col, -1, cv2.LINE_AA)
            cv2.circle(canvas, b, 5, col, -1, cv2.LINE_AA)
    return resize_max(canvas, max_size)


def seam_overlay(pano, label, alpha=0.45):
    """Hangi pikselin hangi görüntüden geldiğini renklendirir, dikişleri beyaz çizer."""
    color = np.zeros_like(pano)
    for i in range(label.max() + 1):
        color[label == i] = PALETTE[i % len(PALETTE)]
    out = cv2.addWeighted(pano, 1 - alpha, color, alpha, 0)
    edges = cv2.morphologyEx(label.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0
    edges &= label >= 0
    out[cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (255, 255, 255)
    return out


def labeled(img, text, height=None):
    if height:
        img = cv2.resize(img, (int(img.shape[1] * height / img.shape[0]), height))
    bar = np.full((48, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def grid(images, cols, gap=12):
    rows = [images[k:k + cols] for k in range(0, len(images), cols)]
    w = max(im.shape[1] for im in images)
    out_rows = []
    for r in rows:
        r = [cv2.copyMakeBorder(im, 0, 0, 0, w - im.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
             for im in r]
        r += [np.full_like(r[0], 255)] * (cols - len(r))
        h = max(im.shape[0] for im in r)
        r = [cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
             for im in r]
        out_rows.append(np.hstack(sum([[im, np.full((h, gap, 3), 255, np.uint8)] for im in r], [])[:-1]))
    W = max(r.shape[1] for r in out_rows)
    out_rows = [cv2.copyMakeBorder(r, 0, gap, 0, W - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
                for r in out_rows]
    return np.vstack(out_rows)
