"""
Panorama Oluşturucu — web arayüzü (Streamlit)

Çalıştırma:
    streamlit run app.py
"""
import glob
import io
import os
import re

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from stitching import Config, stitch

st.set_page_config(page_title="Panorama Oluşturucu", page_icon="🖼️", layout="wide")

DET = {"SIFT": "sift", "ORB": "orb", "AKAZE": "akaze"}
PROJ = {"Silindirik": "cylindrical", "Küresel": "spherical", "Düzlemsel (homografi)": "planar"}
BLEND = {"Çok bantlı": "multiband", "Ağırlıklı ortalama": "feather", "Yok": "none"}


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode(file):
    data = np.frombuffer(file.read(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


st.title("Panorama Oluşturucu")
st.caption("Proje 12 — Temel Görüntü Birleştirme · SIFT/ORB/AKAZE + homografi + OpenCV")

with st.sidebar:
    st.header("Görüntüler")
    sample_sets = sorted(d for d in glob.glob("veri/*") if os.path.isdir(d))
    source = st.radio("Kaynak", ["Kendi fotoğraflarım", "Örnek veri seti"], horizontal=True)
    if source == "Örnek veri seti" and not sample_sets:
        st.info("veri/ klasöründe set yok. Örnek veri için terminalde: python ornek_veri.py")
    if source == "Örnek veri seti" and sample_sets:
        chosen = st.selectbox("Veri seti", sample_sets, format_func=os.path.basename)
        paths = sorted([p for ext in ("jpg", "jpeg", "png") for p in glob.glob(os.path.join(chosen, f"*.{ext}"))],
                       key=lambda p: [int(t) if t.isdigit() else t.lower()
                                      for t in re.split(r"(\d+)", os.path.basename(p))])
        images = [cv2.imread(p) for p in paths]
        names = [os.path.basename(p) for p in paths]
    else:
        files = st.file_uploader("Fotoğrafları seçin (en az 2)", type=["jpg", "jpeg", "png"],
                                 accept_multiple_files=True)
        images = [decode(f) for f in files] if files else []
        names = [f.name for f in files] if files else []

    st.header("Ayarlar")
    det = st.selectbox("Anahtar nokta dedektörü", list(DET))
    proj = st.selectbox("İzdüşüm yüzeyi", list(PROJ))
    auto = st.checkbox("Sırayı otomatik bul", value=True)
    with st.expander("Gelişmiş"):
        ratio = st.slider("Lowe oran testi eşiği", 0.5, 0.95, 0.75, 0.05)
        ransac = st.selectbox("Sağlam kestirim", ["MAGSAC", "RANSAC"])
        thresh = st.slider("RANSAC eşiği (px)", 1.0, 10.0, 3.0, 0.5)
        ba = st.checkbox("Demet ayarlaması (bundle adjustment)", value=True)
        wave = st.checkbox("Dalga düzeltme", value=True)
        exposure = st.checkbox("Pozlama dengeleme", value=True)
        seam = st.checkbox("Dikiş bulma", value=True)
        blend = st.selectbox("Karıştırma", list(BLEND))
        crop = st.checkbox("Siyah kenarları kırp", value=True)
        max_size = st.select_slider("Çalışma çözünürlüğü (uzun kenar)", [800, 1200, 1600, 2000], 1600)
    run = st.button("Panorama oluştur", type="primary", width="stretch",
                    disabled=len(images) < 2)

if images:
    st.subheader(f"Girdi ({len(images)} fotoğraf)")
    cols = st.columns(min(len(images), 9))
    for c, im, n in zip(cols, images, names):
        c.image(rgb(im), caption=n, width="stretch")

if run:
    cfg = Config(detector=DET[det], projection=PROJ[proj], order="auto" if auto else "given",
                 ratio=ratio, ransac=ransac.lower(), ransac_thresh=thresh, bundle_adjust=ba,
                 wave_correct=wave, exposure=exposure, seam="dp" if seam else "voronoi",
                 blend=BLEND[blend], crop=crop, max_size=max_size, debug=True)
    logs = []
    with st.spinner("Birleştiriliyor..."):
        try:
            res = stitch(images, cfg, names, log=logs.append)
            st.session_state["res"] = res
            st.session_state["logs"] = logs
        except Exception as e:
            st.session_state.pop("res", None)
            st.error(f"Birleştirme başarısız: {e}")

res = st.session_state.get("res")
if res is not None:
    m = res.metrics
    st.subheader("Panorama")
    st.image(rgb(res.panorama), width="stretch")
    ok, buf = cv2.imencode(".jpg", res.panorama, [cv2.IMWRITE_JPEG_QUALITY, 95])
    st.download_button("Panoramayı indir (JPG)", buf.tobytes(), "panorama.jpg", "image/jpeg")

    k = st.columns(5)
    k[0].metric("Kullanılan fotoğraf", f"{len(res.order)}/{m['n_input']}")
    k[1].metric("Boyut", f"{m['size'][0]}×{m['size'][1]}")
    k[2].metric("Ort. SSIM (örtüşme)", f"{np.nanmean([o['ssim'] for o in m['overlap']]):.3f}")
    if "ba_rms_after" in m:
        k[3].metric("Yeniden izdüşüm hatası", f"{m['ba_rms_after']:.2f} px",
                    f"{m['ba_rms_after'] - m['ba_rms_before']:.1f} px (BA)", delta_color="inverse")
    k[4].metric("Süre", f"{m['total_seconds']:.1f} sn")
    if m["skipped"]:
        st.warning("Eşleşmediği için atlanan: " + ", ".join(m["skipped"]))
    st.caption("Sıra: " + " → ".join(m["order"]))

    t1, t2, t3, t4, t5 = st.tabs(["Eşleşmeler", "Anahtar noktalar", "Dikiş haritası",
                                  "Pozlama", "Metrikler"])
    with t1:
        st.caption("Yeşil: RANSAC/MAGSAC'ın doğru kabul ettiği eşleşmeler (inlier) · Kırmızı: elenenler")
        for key in [k for k in res.debug if k.startswith("eslesmeler_")]:
            st.image(rgb(res.debug[key]), caption=key.replace("eslesmeler_", "Çift ").replace("_", " – "),
                     width="stretch")
    with t2:
        keys = [k for k in res.debug if k.startswith("anahtar_noktalar_")]
        cols = st.columns(min(len(keys), 4))
        for i, key in enumerate(keys):
            cols[i % len(cols)].image(rgb(res.debug[key]), caption=f"Fotoğraf {key.split('_')[-1]}",
                                      width="stretch")
    with t3:
        st.caption("Her renk bir fotoğrafı, beyaz çizgiler bulunan dikişleri gösterir.")
        st.image(rgb(res.debug["dikis_haritasi"]), width="stretch")
    with t4:
        a, b = st.columns(2)
        a.image(rgb(res.debug["pozlama_once"]), caption="Dengelemeden önce", width="stretch")
        b.image(rgb(res.debug["pozlama_sonra"]), caption="Dengelemeden sonra", width="stretch")
        if "gains" in m:
            st.dataframe(pd.DataFrame(m["gains"], index=["B", "G", "R"]).T, width="stretch")
    with t5:
        st.markdown("**Çift bazında eşleştirme ve homografi**")
        st.dataframe(pd.DataFrame([{k: v for k, v in p.items() if k != "H"} for p in m["pairs"]])
                     .rename(columns={"pair": "Çift", "keypoints": "Anahtar nokta", "matches": "Eşleşme",
                                      "inliers": "Inlier", "inlier_ratio": "Inlier oranı",
                                      "rmse": "H RMSE (px)", "seconds": "Süre (sn)"}),
                     width="stretch")
        st.markdown("**Örtüşme bölgesi benzerliği**")
        st.dataframe(pd.DataFrame(m["overlap"]).rename(columns={"pair": "Çift", "ssim": "SSIM", "psnr": "PSNR (dB)", "pixels": "Piksel"}),
                     width="stretch")
        st.markdown("**Aşama süreleri (sn)**")
        st.bar_chart(pd.Series(m["times"]))
        with st.expander("Homografi matrisleri"):
            for p in m["pairs"]:
                st.markdown(f"`{p['pair']}`")
                st.code(np.array2string(np.array(p["H"]), precision=4, suppress_small=True))
        with st.expander("Günlük"):
            st.code("\n".join(st.session_state.get("logs", [])))
