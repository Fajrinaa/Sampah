import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io, pickle, os, random, warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Klasifikasi Sampah", page_icon="♻️", layout="centered")

st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg,#1a472a,#40916c);
    border-radius:18px; padding:2rem; text-align:center; margin-bottom:1.5rem;
}
.hero h1 { color:#fff !important; font-size:1.9rem; font-weight:800; margin:0; }
.hero p  { color:#b7e4c7 !important; margin:.4rem 0 0; font-size:.95rem; }

.card-organic   { background:#1b4332; border:2px solid #40916c; border-radius:14px; padding:1.2rem; text-align:center; }
.card-anorganic { background:#4a0010; border:2px solid #e63946; border-radius:14px; padding:1.2rem; text-align:center; }
.card-organic   .lbl { color:#b7e4c7 !important; font-size:1.5rem; font-weight:800; }
.card-anorganic .lbl { color:#ffb3ba !important; font-size:1.5rem; font-weight:800; }
.card-organic   .sub { color:#95d5b2 !important; font-size:.85rem; margin-top:.3rem; }
.card-anorganic .sub { color:#ffb3ba !important; font-size:.85rem; margin-top:.3rem; opacity:.8; }

.prow { display:flex; align-items:center; gap:.6rem; margin:.35rem 0; }
.plbl { width:95px; text-align:right; font-weight:600; color:inherit; font-size:.88rem; }
.pbg  { flex:1; background:rgba(128,128,128,.25); border-radius:99px; height:11px; overflow:hidden; }
.pfill{ height:100%; border-radius:99px; }
.pval { width:42px; font-weight:600; color:inherit; font-size:.88rem; }
.go   { background:linear-gradient(90deg,#40916c,#74c69d); }
.ro   { background:linear-gradient(90deg,#e63946,#ff6b6b); }
</style>
""", unsafe_allow_html=True)

# ── helpers ───────────────────────────────────────────────────
GLCM_DIST  = [1,3,5]
GLCM_ANG   = [0, np.pi/4, np.pi/2, 3*np.pi/4]
GLCM_PROPS = ['contrast','dissimilarity','homogeneity','energy','correlation','ASM']

def extract_features(gray):
    from skimage.feature import graycomatrix, graycoprops
    g = graycomatrix(gray, GLCM_DIST, GLCM_ANG, 256, symmetric=True, normed=True)
    out = []
    for p in GLCM_PROPS:
        v = graycoprops(g, p)
        out += [v.mean(), v.std()]
    return np.array(out)

def preprocess(pil_img, do_rembg):
    img_bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    if do_rembg:
        try:
            from rembg import remove as rm
            buf = io.BytesIO(); pil_img.save(buf, "PNG"); buf.seek(0)
            rgba = Image.open(io.BytesIO(rm(buf.read()))).convert("RGBA")
            bg   = Image.new("RGBA", rgba.size, (255,255,255,255))
            img_bgr = cv2.cvtColor(np.array(Image.alpha_composite(bg,rgba).convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception as e:
            st.warning(f"Remove BG gagal: {e}")
    r = cv2.resize(img_bgr,(224,224))
    return cv2.cvtColor(r,cv2.COLOR_BGR2GRAY), r

@st.cache_resource(show_spinner="Memuat model…")
def load_model(path):
    if not os.path.exists(path): return None
    with open(path,"rb") as f: return pickle.load(f)

# ── sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Pengaturan")
    model_path = st.text_input("Nama / path file model (.pkl)", value="model_svm_glcm.pkl")
    do_rembg   = st.toggle("Hapus background otomatis", value=True)
    st.markdown("---")
    st.markdown("### 📖 Cara Penggunaan")
    st.markdown("""
1. 📸 **Upload** foto sampah kamu
2. ⏳ **Tunggu** proses analisis selesai
3. ✅ Lihat hasil — **Organik** atau **Anorganik**
4. 💡 Baca tips pengelolaan sampah yang muncul
""")
    st.markdown("---")
    st.caption("GLCM + SVM · rembg · Streamlit")

# ── hero ──────────────────────────────────────────────────────
st.markdown('<div class="hero"><h1>♻️ Klasifikasi Sampah</h1><p>Upload foto sampah — model menentukan Organik atau Anorganik</p></div>', unsafe_allow_html=True)

# ── status model ──────────────────────────────────────────────
model = load_model(model_path)
if model is None:
    st.error(f"❌ Model tidak ditemukan: `{model_path}`")
    st.markdown("""
**Cara fix:**
1. Di Colab jalankan:
```python
from google.colab import files
files.download('model_svm_glcm.pkl')
```
2. Pindahkan file ke `D:\\Sampah\\`
3. Kalau nama beda, ubah di sidebar
""")
else:
    st.success(f"✅ Model siap — kelas: **{' | '.join(model.classes_)}**")

# ── upload (selalu tampil) ────────────────────────────────────
uploaded = st.file_uploader("📁 Pilih gambar sampah", type=["jpg","jpeg","png","webp","bmp"])

if uploaded:
    pil_img = Image.open(uploaded)
    c1, c2  = st.columns(2, gap="medium")
    c1.markdown("**Gambar asli**")
    c1.image(pil_img, use_container_width=True)

    if model is None:
        st.warning("⚠️ Gambar berhasil diupload, tapi model belum ada. Fix dulu sesuai petunjuk di atas.")
    else:
        with st.spinner("Memproses…"):
            gray, bgr = preprocess(pil_img, do_rembg)
        c2.markdown("**Setelah preprocessing**")
        c2.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

        with st.spinner("Memprediksi…"):
            feat  = extract_features(gray).reshape(1,-1)
            pred  = model.predict(feat)[0]
            proba = model.predict_proba(feat)[0]

        st.markdown("---")
        card  = "card-organic" if pred=="Organic" else "card-anorganic"
        icon  = "🍃" if pred=="Organic" else "🔩"
        st.markdown(f'<div class="{card}"><div class="lbl">{icon} {pred.upper()}</div><div class="sub">Hasil prediksi GLCM + SVM</div></div>', unsafe_allow_html=True)

        st.markdown("#### Probabilitas")
        for cls, p in zip(model.classes_, proba):
            clr = "go" if cls=="Organic" else "ro"
            pct = p*100
            st.markdown(f'''<div class="prow">
              <span class="plbl">{cls}</span>
              <div class="pbg"><div class="pfill {clr}" style="width:{pct:.1f}%"></div></div>
              <span class="pval">{pct:.1f}%</span>
            </div>''', unsafe_allow_html=True)

        TIPS = {
            "Organic":   ["🍃 Bisa dijadikan **kompos** untuk pupuk tanaman.","🌱 Pisahkan agar penguraian lebih cepat.","🪣 Gunakan tempat sampah **hijau** untuk organik."],
            "Anorganic": ["♻️ Bisa **didaur ulang** — pastikan bersih dulu.","🛍️ Kurangi plastik sekali pakai.","🗑️ Gunakan tempat sampah **kuning** untuk anorganik."],
        }
        st.info(random.choice(TIPS.get(pred, TIPS["Organic"])))

        names = [f"{p}_{s}" for p in GLCM_PROPS for s in ("mean","std")]
        with st.expander("🔬 Detail fitur GLCM"):
            cols = st.columns(3)
            for i,(n,v) in enumerate(zip(names, feat[0])):
                cols[i%3].metric(n, f"{v:.5f}")
else:
    st.info("⬆️ Upload foto sampah untuk mulai prediksi.")
