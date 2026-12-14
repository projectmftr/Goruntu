"""
Çift eşleştirme ve görüntü sırasının otomatik bulunması.
"""
import itertools
import time

import numpy as np

from . import features, homography


class PairInfo:
    """İki görüntü arasındaki eşleşme sonucu (i -> j)."""

    def __init__(self, i, j, matches, p1, p2, H, inliers, seconds):
        self.i, self.j = i, j
        self.matches = matches
        self.p1, self.p2 = p1, p2          # tüm iyi eşleşmelerin koordinatları
        self.H = H                         # i -> j homografisi
        self.inliers = inliers             # bool maske
        self.seconds = seconds

    @property
    def n_inliers(self):
        return int(self.inliers.sum()) if self.inliers is not None else 0

    @property
    def inlier_ratio(self):
        return self.n_inliers / max(len(self.matches), 1)

    @property
    def rmse(self):
        if self.H is None or self.n_inliers == 0:
            return float("nan")
        return homography.rmse(self.H, self.p1[self.inliers], self.p2[self.inliers])

    def reversed(self):
        Hinv = None if self.H is None else np.linalg.inv(self.H)
        return PairInfo(self.j, self.i, self.matches, self.p2, self.p1,
                        None if Hinv is None else Hinv / Hinv[2, 2], self.inliers, self.seconds)


def match_pair(feats, i, j, detector, ratio=0.75, method="magsac", thresh=3.0):
    t = time.perf_counter()
    (k1, d1), (k2, d2) = feats[i], feats[j]
    m = features.match(d1, d2, detector, ratio)
    p1, p2 = homography.points(k1, k2, m)
    try:
        H, inl = homography.estimate(p1, p2, method, thresh)
    except RuntimeError:
        H, inl = None, np.zeros(len(m), bool)
    return PairInfo(i, j, m, p1, p2, H, inl, time.perf_counter() - t)


def match_all(feats, detector, pairs=None, **kw):
    """Verilen (ya da tüm) çiftler için eşleştirme. Sözlük: (i, j) -> PairInfo, i < j."""
    n = len(feats)
    pairs = pairs if pairs is not None else list(itertools.combinations(range(n), 2))
    return {(i, j): match_pair(feats, i, j, detector, **kw) for i, j in pairs}


def get(pairs, i, j):
    """(i, j) yönünde PairInfo (gerekirse tersini alarak)."""
    if (i, j) in pairs:
        return pairs[i, j]
    if (j, i) in pairs:
        return pairs[j, i].reversed()
    return None


def find_chain(pairs, n, min_inliers=20):
    """
    Eşleşme grafiğinden soldan sağa bir görüntü zinciri kurar.
      1) Kenar ağırlığı = inlier sayısı. Kenarlar büyükten küçüğe gezilir (Kruskal);
         döngü oluşturan ya da bir düğümün 2'den fazla komşusu olmasına yol açan
         kenar alınmaz -> sonuç bir veya birkaç zincirdir.
      2) En uzun zincir seçilir; hiçbir zincire bağlanamayan görüntüler atlanır.
      3) Zincir yönü homografinin yatay öteleme bileşenine göre soldan sağa çevrilir.
    """
    parent = list(range(n))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    adj = {i: [] for i in range(n)}
    edges = sorted(((p.n_inliers, i, j) for (i, j), p in pairs.items()
                    if p.H is not None and p.n_inliers >= min_inliers), reverse=True)
    for _, i, j in edges:
        if len(adj[i]) >= 2 or len(adj[j]) >= 2 or root(i) == root(j):
            continue
        parent[root(i)] = root(j)
        adj[i].append(j)
        adj[j].append(i)

    best = []
    for s in [i for i in range(n) if len(adj[i]) <= 1]:
        path, prev, cur = [s], None, s
        while True:
            nxt = [x for x in adj[cur] if x != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            path.append(cur)
        if len(path) > len(best):
            best = path
    if len(best) > 1:
        p = get(pairs, best[0], best[1])
        # best[0] solda ise noktaları best[1]'de sola kayar (öteleme < 0)
        if p.H[0, 2] > 0:
            best = best[::-1]
    skipped = sorted(set(range(n)) - set(best))
    return best, skipped
