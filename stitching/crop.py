"""Panoramadan siyah kenar kalmayacak şekilde en büyük dikdörtgenin kesilmesi."""
import cv2
import numpy as np


def largest_rectangle(mask):
    """
    İkili maskede tamamen dolu en büyük eksen-hizalı dikdörtgen.
    Her satır için sütun yükseklikleri histogramı tutulur ve "histogramdaki en büyük
    dikdörtgen" problemi yığın (stack) ile O(W) sürede çözülür. Toplam: O(W·H).
    """
    h, w = mask.shape
    heights = np.zeros(w, np.int32)
    best, rect = 0, (0, 0, w, h)
    filled = mask > 0
    for y in range(h):
        heights = np.where(filled[y], heights + 1, 0)
        stack = []
        for x in range(w + 1):
            cur = int(heights[x]) if x < w else 0
            start = x
            while stack and stack[-1][1] >= cur:
                sx, sh = stack.pop()
                if sh * (x - sx) > best:
                    best, rect = sh * (x - sx), (sx, y - sh + 1, x - sx, sh)
                start = sx
            stack.append((start, cur))
    return rect


def auto_crop(pano, valid, scale=0.2):
    """Hız için küçültülmüş maskede hesaplanır, sonra ölçeklenir."""
    m = (valid > 0).astype(np.uint8) * 255
    small = cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    small = cv2.erode(small, np.ones((3, 3), np.uint8))
    x, y, w, h = [int(round(v / scale)) for v in largest_rectangle(small)]
    return pano[y:y + h, x:x + w], (x, y, w, h)
