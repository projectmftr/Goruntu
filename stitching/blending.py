"""
Birleştirme: pozlama dengeleme, dikiş bulma ve çok bantlı karıştırma.
"""
import cv2
import numpy as np


def to_canvas(warped, size):
    W, H = size
    imgs, masks = [], []
    for w in warped:
        ci = np.zeros((H, W, 3), np.uint8)
        cm = np.zeros((H, W), bool)
        x, y = w.corner
        hh, ww = w.mask.shape
        ci[y:y + hh, x:x + ww] = w.img
        cm[y:y + hh, x:x + ww] = w.mask > 0
        imgs.append(ci)
        masks.append(cm)
    return imgs, masks


# ---------------------------------------------------------------------------
# Pozlama dengeleme
# ---------------------------------------------------------------------------
def gain_compensation(imgs, masks, sigma_n=10.0, sigma_g=0.1):
    """
    Her görüntü ve kanal için bir kazanç g_i bulunur. Amaç fonksiyonu
    (Brown & Lowe, 2007, denklem 29):

        e = 1/2 Σ_ij N_ij [ (g_i I_ij - g_j I_ji)^2 / σ_N^2 + (1 - g_i)^2 / σ_g^2 ]

    I_ij: i görüntüsünün j ile örtüşen bölgedeki ortalama yoğunluğu,
    N_ij: örtüşen piksel sayısı. İkinci terim kazançları 1'e yakın tutar.
    Doğrusal denklem sistemi kapalı biçimde çözülür.
    """
    n = len(imgs)
    gains = np.ones((n, 3))
    for ch in range(3):
        A = np.zeros((n, n))
        b = np.zeros(n)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                ov = masks[i] & masks[j]
                N = ov.sum()
                if N == 0:
                    continue
                Ii = imgs[i][..., ch][ov].astype(np.float64).mean()
                Ij = imgs[j][..., ch][ov].astype(np.float64).mean()
                A[i, i] += N * (2 * Ii * Ii / sigma_n ** 2 + 1 / sigma_g ** 2)
                A[i, j] -= N * 2 * Ii * Ij / sigma_n ** 2
                b[i] += N / sigma_g ** 2
        if np.abs(A).sum() > 0:
            gains[:, ch] = np.linalg.solve(A + np.eye(n) * 1e-9, b + 1e-9)
    out = []
    for img, g in zip(imgs, gains):
        out.append(cv2.merge([cv2.LUT(img[..., c], np.clip(np.arange(256) * g[c], 0, 255)
                                      .astype(np.uint8)) for c in range(3)]))
    return out, gains


# ---------------------------------------------------------------------------
# Dikiş bulma
# ---------------------------------------------------------------------------
def initial_labels(masks):
    H, W = masks[0].shape
    label = np.full((H, W), -1, np.int32)
    for i, m in enumerate(masks):
        label[(label == -1) & m] = i
    return label


def _dp_seam(cost):
    """Yukarıdan aşağı, her satırda en fazla 1 piksel kayan en düşük maliyetli yol."""
    h, w = cost.shape
    acc = cost.astype(np.float64).copy()
    back = np.zeros((h, w), np.int8)
    for y in range(1, h):
        prev = acc[y - 1]
        stack = np.vstack([np.r_[1e18, prev[:-1]], prev, np.r_[prev[1:], 1e18]])
        k = stack.argmin(0)
        acc[y] += stack[k, np.arange(w)]
        back[y] = k - 1
    seam = np.zeros(h, np.int32)
    seam[-1] = int(acc[-1].argmin())
    for y in range(h - 1, 0, -1):
        seam[y - 1] = np.clip(seam[y] + back[y, seam[y]], 0, w - 1)
    return seam


def find_seams(imgs, masks, center_weight=60.0, center_scale=25.0):
    """
    Komşu görüntüler (i, i+1) arasındaki örtüşmede, renk farkı + yatay gradyan farkı
    maliyetinin en düşük olduğu dikiş dinamik programlama ile bulunur.
    Örtüşme kenarlarına yaklaşan dikişe ceza verilir; böylece dikişin her iki
    yanında karıştırma için yer kalır. Hareketli/paralakslı nesneler kesilmez.
    Dönüş: her pikselin hangi görüntüden alınacağını gösteren etiket haritası.
    """
    label = initial_labels(masks)
    for i in range(len(imgs) - 1):
        j = i + 1
        ov = masks[i] & masks[j]
        if not ov.any():
            continue
        ys, xs = np.where(ov.any(1))[0], np.where(ov.any(0))[0]
        y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
        a = imgs[i][y0:y1, x0:x1].astype(np.float32)
        b = imgs[j][y0:y1, x0:x1].astype(np.float32)
        o = ov[y0:y1, x0:x1]
        ga = cv2.Sobel(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0)
        gb = cv2.Sobel(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0)
        cost = cv2.GaussianBlur(np.abs(a - b).sum(2) + 0.5 * np.abs(ga - gb), (5, 5), 0)
        dist = cv2.distanceTransform(o.astype(np.uint8), cv2.DIST_L2, 3)
        cost += center_weight * np.exp(-dist / center_scale)
        cost[~o] = 1e6
        cost[~o.any(1)] = 0
        seam = _dp_seam(cost)
        right = np.arange(cost.shape[1])[None, :] >= seam[:, None]
        sub = label[y0:y1, x0:x1]
        region = o & np.isin(sub, (i, j))
        sub[region & ~right] = i
        sub[region & right] = j
    return label


def voronoi_labels(masks):
    """Dikiş bulma kapalıyken: her piksel kendi görüntü merkezine en uzak olmayan (en içteki) görüntüye."""
    best = np.full(masks[0].shape, -1.0, np.float32)
    label = np.full(masks[0].shape, -1, np.int32)
    for i, m in enumerate(masks):
        d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
        upd = d > best
        best[upd] = d[upd]
        label[upd & m] = i
    return label


# ---------------------------------------------------------------------------
# Karıştırma
# ---------------------------------------------------------------------------
def fill_invalid(img, valid, levels=8):
    """Geçersiz pikselleri piramit "push-pull" ile doldurur (siyah kenar sızmasını önler)."""
    img = img.astype(np.float32)
    w = valid.astype(np.float32)
    pyr = [(img * w[..., None], w)]
    for _ in range(levels):
        im, ww = pyr[-1]
        if min(im.shape[:2]) < 4:
            break
        pyr.append((cv2.pyrDown(im), cv2.pyrDown(ww)))
    im, ww = pyr[-1]
    cur = im / np.maximum(ww, 1e-6)[..., None]
    for im, ww in reversed(pyr[:-1]):
        up = cv2.pyrUp(cur, dstsize=(im.shape[1], im.shape[0]))
        cur = np.where(ww[..., None] > 1e-3, im / np.maximum(ww, 1e-6)[..., None], up)
    return cur


def multiband_blend(imgs, masks, label, levels=6):
    """
    Çok bantlı karıştırma (Burt & Adelson, 1983). Her görüntü Laplace piramidine
    ayrılır; k. seviyede ağırlık olarak etiket maskesinin Gauss piramidi kullanılır.
    Düşük frekanslar geniş, yüksek frekanslar dar bir bölgede karıştırılır:
    parlaklık geçişleri yumuşar, ayrıntılar bulanıklaşmaz.
    """
    H, W = label.shape
    ph, pw = (-H) % (2 ** levels), (-W) % (2 ** levels)
    acc = wsum = None
    for i, (img, m) in enumerate(zip(imgs, masks)):
        f = cv2.copyMakeBorder(fill_invalid(img, m), 0, ph, 0, pw, cv2.BORDER_REFLECT)
        wgt = cv2.copyMakeBorder((label == i).astype(np.float32), 0, ph, 0, pw,
                                 cv2.BORDER_CONSTANT, value=0)
        gi, gw = [f], [wgt]
        for _ in range(levels):
            gi.append(cv2.pyrDown(gi[-1]))
            gw.append(cv2.pyrDown(gw[-1]))
        lp = [gi[k] - cv2.pyrUp(gi[k + 1], dstsize=(gi[k].shape[1], gi[k].shape[0]))
              for k in range(levels)] + [gi[-1]]
        if acc is None:
            acc = [l * g[..., None] for l, g in zip(lp, gw)]
            wsum = [g.copy() for g in gw]
        else:
            for k in range(levels + 1):
                acc[k] += lp[k] * gw[k][..., None]
                wsum[k] += gw[k]
    lp = [a / np.maximum(w, 1e-6)[..., None] for a, w in zip(acc, wsum)]
    res = lp[-1]
    for k in range(levels - 1, -1, -1):
        res = cv2.pyrUp(res, dstsize=(lp[k].shape[1], lp[k].shape[0])) + lp[k]
    res = np.clip(res[:H, :W], 0, 255).astype(np.uint8)
    res[label < 0] = 0
    return res


def feather_blend(imgs, masks):
    """Klasik ağırlıklı ortalama: ağırlık = görüntü kenarına uzaklık. Hayalet görüntüye açıktır."""
    acc = np.zeros(imgs[0].shape, np.float32)
    wsum = np.zeros(masks[0].shape, np.float32)
    for img, m in zip(imgs, masks):
        d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
        acc += img.astype(np.float32) * d[..., None]
        wsum += d
    return np.clip(acc / np.maximum(wsum, 1e-6)[..., None], 0, 255).astype(np.uint8)


def hard_blend(imgs, label):
    """Karıştırma yok: her piksel doğrudan etiketindeki görüntüden alınır."""
    out = np.zeros_like(imgs[0])
    for i, img in enumerate(imgs):
        out[label == i] = img[label == i]
    return out
