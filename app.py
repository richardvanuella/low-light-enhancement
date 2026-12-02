import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from pathlib import Path

# ============================================================
# KONFIGURASI
# ============================================================
INPUT_FOLDER = Path("input_images")
SUPPORTED_FORMATS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

st.set_page_config(
    page_title="Low-Light Image Enhancement",
    page_icon="💡",
    layout="wide",
)


# ============================================================
# METODE ENHANCEMENT
# ============================================================
def gamma_correction(image, gamma=0.5):
    table = np.array(
        [((i / 255.0) ** gamma) * 255 for i in range(256)]
    ).astype("uint8")
    return cv2.LUT(image, table)


def apply_clahe(image, clip_limit=2.0, tile_size=8):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit, tileGridSize=(tile_size, tile_size)
    )
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_median_filter(image, ksize=3):
    return cv2.medianBlur(image, ksize)


def apply_sharpening(image):
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    return cv2.filter2D(image, -1, kernel)


def combined_enhancement(image, gamma, clip_limit, tile_size, ksize):
    result = gamma_correction(image, gamma)
    result = apply_clahe(result, clip_limit, tile_size)
    result = apply_median_filter(result, ksize)
    result = apply_sharpening(result)
    return result


# ============================================================
# EVALUASI KUALITAS CITRA
# ============================================================
def calculate_metrics(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)
    contrast = np.std(gray)
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256])
    probability = histogram / histogram.sum()
    probability = probability[probability > 0]
    entropy = -np.sum(probability * np.log2(probability))
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    return {
        "Brightness": round(float(brightness), 2),
        "Contrast": round(float(contrast), 2),
        "Entropy": round(float(entropy), 2),
        "Sharpness": round(float(sharpness), 2),
    }


def build_evaluation(images):
    rows = []
    for name, image in images.items():
        metrics = calculate_metrics(image)
        metrics["Method"] = name
        rows.append(metrics)
    df = pd.DataFrame(rows)
    return df[["Method", "Brightness", "Contrast", "Entropy", "Sharpness"]]


# ============================================================
# VISUALISASI
# ============================================================
def histogram_figure(original, enhanced, enhanced_label):
    original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    enhanced_gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.hist(original_gray.ravel(), bins=256, range=(0, 256),
            alpha=0.5, label="Original")
    ax.hist(enhanced_gray.ravel(), bins=256, range=(0, 256),
            alpha=0.5, label=enhanced_label)
    ax.set_title("Histogram Comparison")
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def to_png_bytes(image_bgr):
    ok, buffer = cv2.imencode(".png", image_bgr)
    return buffer.tobytes() if ok else b""


# ============================================================
# LOAD GAMBAR
# ============================================================
def load_from_upload(uploaded_file):
    data = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def list_folder_images():
    if not INPUT_FOLDER.exists():
        return []
    return sorted(
        p for p in INPUT_FOLDER.iterdir()
        if p.suffix.lower() in SUPPORTED_FORMATS
    )


# ============================================================
# SIDEBAR
# ============================================================
st.title("💡 Low-Light Image Enhancement")
st.caption(
    "Gamma Correction • CLAHE • Median Filtering • Sharpening • Kombinasi"
)

with st.sidebar:
    st.header("1. Sumber Gambar")
    folder_images = list_folder_images()
    options = ["Upload gambar"]
    if folder_images:
        options.append("Pilih dari folder input_images")
    source = st.radio("Sumber", options, label_visibility="collapsed")

    original = None
    image_name = ""

    if source == "Upload gambar":
        uploaded = st.file_uploader(
            "Pilih file gambar",
            type=[f.strip(".") for f in SUPPORTED_FORMATS],
        )
        if uploaded is not None:
            original = load_from_upload(uploaded)
            image_name = uploaded.name
    else:
        selected = st.selectbox(
            "Pilih gambar", folder_images, format_func=lambda p: p.name
        )
        if selected is not None:
            original = cv2.imread(str(selected))
            image_name = selected.name

    st.header("2. Parameter")
    gamma = st.slider("Gamma (lebih kecil = lebih terang)",
                      0.1, 2.0, 0.5, 0.05)
    clip_limit = st.slider("CLAHE clip limit", 1.0, 10.0, 2.0, 0.5)
    tile_size = st.slider("CLAHE tile grid size", 2, 16, 8)
    ksize = st.select_slider("Median filter kernel", options=[3, 5, 7, 9],
                             value=3)

    if st.button("Reset parameter"):
        st.rerun()

# ============================================================
# HALAMAN UTAMA
# ============================================================
if original is None:
    st.info("👈 Upload gambar atau pilih dari folder `input_images` "
            "di sidebar untuk memulai.")
    st.stop()

if original.size == 0:
    st.error("Gagal membaca gambar!")
    st.stop()

images = {
    "Original": original,
    "Gamma Correction": gamma_correction(original, gamma),
    "CLAHE": apply_clahe(original, clip_limit, tile_size),
    "Median Filtering": apply_median_filter(original, ksize),
    "Sharpening": apply_sharpening(original),
    "Combined Enhancement": combined_enhancement(
        original, gamma, clip_limit, tile_size, ksize
    ),
}

h, w = original.shape[:2]
st.subheader(f"📷 {image_name}  ({w} × {h} px)")

tab_compare, tab_hist, tab_eval, tab_download = st.tabs(
    ["🖼️ Perbandingan", "📊 Histogram", "📋 Evaluasi", "⬇️ Download"]
)

# --- Tab perbandingan ---
with tab_compare:
    view = st.radio(
        "Mode tampilan",
        ["Grid semua metode", "Sebelum vs Sesudah"],
        horizontal=True,
    )

    if view == "Grid semua metode":
        names = list(images.keys())
        for row_start in range(0, len(names), 3):
            cols = st.columns(3)
            for col, name in zip(cols, names[row_start:row_start + 3]):
                with col:
                    st.image(images[name], channels="BGR",
                             caption=name, use_container_width=True)
    else:
        method = st.selectbox(
            "Metode pembanding",
            [n for n in images if n != "Original"],
            index=len(images) - 2,
        )
        left, right = st.columns(2)
        with left:
            st.image(original, channels="BGR", caption="Original",
                     use_container_width=True)
        with right:
            st.image(images[method], channels="BGR", caption=method,
                     use_container_width=True)

# --- Tab histogram ---
with tab_hist:
    hist_method = st.selectbox(
        "Bandingkan Original dengan",
        [n for n in images if n != "Original"],
        index=len(images) - 2,
        key="hist_method",
    )
    fig = histogram_figure(original, images[hist_method], hist_method)
    st.pyplot(fig)
    plt.close(fig)

# --- Tab evaluasi ---
with tab_eval:
    df = build_evaluation(images)
    st.dataframe(df, use_container_width=True, hide_index=True)

    metric = st.selectbox(
        "Visualisasikan metrik", ["Brightness", "Contrast", "Entropy",
                                  "Sharpness"]
    )
    st.bar_chart(df.set_index("Method")[metric])

    st.download_button(
        "Download tabel evaluasi (CSV)",
        df.to_csv(index=False).encode("utf-8"),
        file_name="evaluasi.csv",
        mime="text/csv",
    )

# --- Tab download ---
with tab_download:
    dl_method = st.selectbox("Pilih hasil yang ingin diunduh",
                             list(images.keys()),
                             index=len(images) - 1)
    st.image(images[dl_method], channels="BGR", caption=dl_method,
             width=500)
    stem = Path(image_name).stem
    st.download_button(
        f"Download {dl_method} (PNG)",
        to_png_bytes(images[dl_method]),
        file_name=f"{stem}_{dl_method.lower().replace(' ', '_')}.png",
        mime="image/png",
    )
