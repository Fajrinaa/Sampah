import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Klasifikasi Sampah",
    page_icon="♻️",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (dark + light mode safe) ──────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.hero {
    background: linear-gradient(135deg, #1a472a 0%, #2d6a4f 60%, #40916c 100%);
    border-radius: 20px;
    padding: 2.5rem 2rem;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 8px 32px rgba(26,71,42,0.3);
}
.hero h1 { color: #ffffff !important; font-size: 2rem; font-weight: 800; margin: 0; letter-spacing: -0.5px; }
.hero p  { color: #b7e4c7 !important; font-size: 1rem; margin: 0.5rem 0 0; }

.result-card {
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    margin: 1rem 0;
    border: 2px solid transparent;
}
.organic   { background: #1b4332; border-color: #40916c; }
.anorganic { background: #4a0010; border-color: #e63946; }

.result-label { font-size: 1.6rem; font-weight: 800; letter-spacing: -0.5px; }
.organic   .result-label { color: #b7e4c7 !important; }
.anorganic .result-label { color: #ffb3ba !important; }

.result-sub { font-size: 0.88rem; margin-top: 0.3rem; color: #aaaaaa !important; }

.prob-row {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin: 0.4rem 0;
    font-size: 0.9rem;
}
.prob-label { width: 90px; text-align: right; font-weight: 600; color: inherit; }
.prob-bar-bg {
    flex: 1;
    background: rgba(128,128,128,0.2);
    border-radius: 99px;
    height: 12px;
    overflow: hidden;
}
.prob-bar-fill { height: 100%; border-radius: 99px; }
.organic-bar   { background: linear-gradient(90deg, #40916c, #74c69d); }
.anorganic-bar { background: linear-gradient(90deg, #e63946, #ff6b6b); }
.prob-value { width: 45px; font-weight: 600; color: inherit; }

.tip-box {
    background: rgba(64,145,108,0.15);
    border-left: 4px solid #40916c;
    border-radius: 8px;
    padding: 0.9rem 1rem;
    font-size: 0.88rem;
    color: inherit;
    margin-top: 1rem;
}

.warn-box {
    background: rgba(230,57,70,0.1);
    border-left: 4px solid #e63946;
    border-radius: 8px;
    padding: 0.9rem 1rem;
    font-size: 0.9rem;
    color: inherit;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────
IMG_SIZE       = (224, 224)
GLCM_DISTANCES = [1, 3, 5]
GLCM_ANGLES    = [0, np.pi/4, np.pi/2, 3*np.pi/4]
GLCM_PROPS     = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
CLASSES        = ['Organic', 'Anorganic']

TIPS = {
    "Organic": [
        "🍃 Sampah organik bisa dijadikan **kompos** untuk pupuk tanaman.",
        "🌱 Pisahkan dari sampah anorganik agar proses penguraian lebih cepat.",
        "🪣 Gunakan tempat sampah berwarna **hijau** untuk sampah organik.",
    ],
    "Anorganic": [
        "♻️ Sampah anorganik bisa **didaur ulang** — pastikan bersih sebelum dibuang.",
        "🛍️ Kurangi plastik sekali pakai dan ganti dengan alternatif ramah lingkungan.",
        "🗑️ Gunakan tempat sampah berwarna **kuning** untuk sampah anorganik.",
    ],
}

# ── Feature extraction ────────────────────────────────────────
def extract_glcm_features(gray_img: np.ndarray) -> np.ndarray:
    from skimage.feature import graycomatrix, graycoprops
    glcm = graycomatrix(
        gray_img,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=256,
        symmetric=True,
        normed=True,
    )
    features = []
    for prop in GLCM_PROPS:
        vals = graycoprops(glcm, prop)
        features.extend([vals.mean(), vals.std()])
    return np.array(features)


def preprocess_image(pil_img: Image.Image, remove_bg: bool = True) -> tuple:
    img_rgb = pil_img.convert("RGB")
    img_bgr = cv2.cvtColor(np.array(img_rgb), cv2.COLOR_RGB2BGR)

    if remove_bg:
        try:
            from rembg import remove as rembg_remove
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            buf.seek(0)
            result_bytes = rembg_remove(buf.read())
            result_rgba  = Image.open(io.BytesIO(result_bytes)).convert("RGBA")
            bg = Image.new("RGBA", result_rgba.size, (255, 255, 255, 255))
            combined = Image.alpha_composite(bg, result_rgba).convert("RGB")
            img_bgr = cv2.cvtColor(np.array(combined), cv2.COLOR_RGB2BGR)
        except Exception as e:
            st.sidebar.warning(f"⚠️ Remove BG gagal ({e}). Lanjut tanpa remove BG.")

    img_resized = cv2.resize(img_bgr, IMG_SIZE)
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    return gray, img_resized


@st.cache_resource(show_spinner="Memuat model…")
def load_model(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Pengaturan")

    model_path = st.text_input(
        "Path model (.pkl)",
        value="model_svm_glcm.pkl",
        help="Letakkan file model di folder yang sama dengan app.py",
    )

    remove_bg = st.toggle("Hapus background (rembg)", value=True)

    st.markdown("---")
    st.markdown("### 📖 Panduan singkat")
    st.markdown(
        "1. Pastikan file **.pkl** ada di folder `D:\\Sampah\\`\n"
        "2. Upload foto sampah\n"
        "3. Lihat hasil prediksi"
    )
    st.markdown("---")
    st.caption("GLCM + SVM · rembg · Streamlit")


# ── Hero ──────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>♻️ Klasifikasi Sampah</h1>
  <p>Upload foto sampah — model akan menentukan <b>Organik</b> atau <b>Anorganik</b></p>
</div>
""", unsafe_allow_html=True)


# ── Load model ────────────────────────────────────────────────
model = load_model(model_path)

if model is None:
    st.markdown(f"""
    <div class="warn-box">
        ⚠️ <b>Model belum ditemukan</b> di <code>{model_path}</code><br><br>
        Cara fix:<br>
        1. Download model dari Google Colab:<br>
        <code>from google.colab import files<br>files.download('model_svm_glcm.pkl')</code><br><br>
        2. Pindahkan file .pkl ke folder <code>D:\\Sampah\\</code><br>
        3. Kalau nama file beda, ubah di sidebar atas
    </div>
    """, unsafe_allow_html=True)
    model_ok = False
else:
    st.success(f"✅ Model dimuat — kelas: **{' | '.join(model.classes_)}**")
    model_ok = True


# ── Upload ────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Pilih gambar sampah (JPG / PNG / WEBP)",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
)

if uploaded:
    pil_img = Image.open(uploaded)

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.markdown("**📷 Gambar asli**")
        st.image(pil_img, use_container_width=True)

    if not model_ok:
        st.warning("⚠️ Model belum dimuat. Silakan fix dulu sesuai petunjuk di atas, lalu refresh halaman.")
    else:
        with st.spinner("🔍 Memproses gambar…"):
            gray, color_bgr = preprocess_image(pil_img, remove_bg=remove_bg)
            color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

        with col2:
            st.markdown("**🖼️ Setelah preprocessing**")
            st.image(color_rgb, use_container_width=True)

        with st.spinner("🤖 Memprediksi…"):
            feat  = extract_glcm_features(gray).reshape(1, -1)
            pred  = model.predict(feat)[0]
            proba = model.predict_proba(feat)[0]

        css_class = "organic" if pred == "Organic" else "anorganic"
        icon      = "🍃" if pred == "Organic" else "🔩"

        st.markdown(f"""
        <div class="result-card {css_class}">
            <div class="result-label">{icon} {pred.upper()}</div>
            <div class="result-sub">Hasil prediksi model GLCM + SVM</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### Probabilitas per kelas")
        for cls, prob in zip(model.classes_, proba):
            bar_class = "organic-bar" if cls == "Organic" else "anorganic-bar"
            pct = prob * 100
            st.markdown(f"""
            <div class="prob-row">
                <span class="prob-label">{cls}</span>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill {bar_class}" style="width:{pct:.1f}%"></div>
                </div>
                <span class="prob-value">{pct:.1f}%</span>
            </div>
            """, unsafe_allow_html=True)

        feature_names = [f"{p}_{s}" for p in GLCM_PROPS for s in ("mean", "std")]
        with st.expander("🔬 Lihat fitur GLCM yang diekstrak"):
            cols = st.columns(3)
            for i, (name, val) in enumerate(zip(feature_names, feat[0])):
                cols[i % 3].metric(label=name, value=f"{val:.5f}")

        import random
        tip = random.choice(TIPS.get(pred, TIPS["Organic"]))
        st.markdown(f'<div class="tip-box">💡 <b>Tips:</b> {tip}</div>', unsafe_allow_html=True)

else:
    st.info("⬆️ Upload foto sampah untuk memulai prediksi.")
