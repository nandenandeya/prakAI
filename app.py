import streamlit as st
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import io

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="🎨 Color Palette Extractor",
    page_icon="🎨",
    layout="wide",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* Background */
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        color: #eaeaea;
    }

    /* Title */
    h1 {
        text-align: center;
        font-size: 2.8rem !important;
        background: linear-gradient(90deg, #e94560, #f5a623, #0f3460);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem !important;
    }

    /* Subtitle */
    .subtitle {
        text-align: center;
        color: #a0aec0;
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    /* Cards */
    .color-card {
        border-radius: 16px;
        padding: 1.2rem;
        background: rgba(255,255,255,0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.1);
        margin-bottom: 1rem;
    }

    /* Color swatch */
    .swatch-container {
        display: flex;
        gap: 12px;
        flex-wrap: wrap;
        justify-content: center;
        margin: 1rem 0;
    }

    .swatch {
        width: 80px;
        height: 80px;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
        transition: transform 0.2s;
    }

    /* Info box */
    .info-box {
        background: rgba(255,255,255,0.07);
        border-left: 4px solid #e94560;
        border-radius: 0 8px 8px 0;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
        color: #cbd5e0;
    }

    /* Metric */
    .metric-box {
        background: rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.1);
    }

    /* Uploader */
    .stFileUploader > div {
        background: rgba(255,255,255,0.05) !important;
        border: 2px dashed rgba(255,255,255,0.2) !important;
        border-radius: 16px !important;
    }

    /* Slider */
    .stSlider > div {
        color: #eaeaea;
    }

    /* Section header */
    .section-header {
        font-size: 1.2rem;
        font-weight: 700;
        color: #f5a623;
        border-bottom: 2px solid rgba(245,166,35,0.3);
        padding-bottom: 0.4rem;
        margin-bottom: 1rem;
    }

    /* Hex badge */
    .hex-badge {
        display: inline-block;
        background: rgba(255,255,255,0.1);
        border-radius: 6px;
        padding: 2px 8px;
        font-family: monospace;
        font-size: 0.85rem;
        color: #eaeaea;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  HELPER FUNCTIONS
# ─────────────────────────────────────────────

def rgb_to_hex(rgb):
    """Konversi tuple RGB ke hex string."""
    return "#{:02X}{:02X}{:02X}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def get_text_color(bg_rgb):
    """Pilih warna teks putih/hitam supaya kontras dengan background."""
    luminance = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
    return "#000000" if luminance > 140 else "#FFFFFF"


def extract_colors(image: Image.Image, k: int, max_pixels: int = 10000):
    """
    Ekstrak K warna dominan dari gambar menggunakan K-Means Clustering.
    
    Returns:
        colors      : list of RGB tuples (centroid)
        labels      : array label tiap pixel
        inertias    : inertia per nilai K (untuk Elbow Method)
        pixel_sample: sample pixel yang dipakai clustering
    """
    # 1. Resize supaya tidak terlalu berat
    img_array = np.array(image.convert("RGB"))
    h, w, c = img_array.shape

    # 2. Reshape → (n_pixels, 3) — setiap baris = satu titik data [R, G, B]
    pixels = img_array.reshape(-1, 3).astype(float)

    # 3. Ambil sample supaya lebih cepat
    if len(pixels) > max_pixels:
        idx = np.random.choice(len(pixels), max_pixels, replace=False)
        pixel_sample = pixels[idx]
    else:
        pixel_sample = pixels

    # 4. Jalankan K-Means
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(pixel_sample)

    colors = kmeans.cluster_centers_  # centroid = warna dominan
    labels = kmeans.labels_

    # 5. Hitung proporsi tiap cluster
    unique, counts = np.unique(labels, return_counts=True)
    proportions = counts / counts.sum()

    # 6. Urutkan berdasarkan proporsi (terbesar duluan)
    sorted_idx = np.argsort(proportions)[::-1]
    colors = colors[sorted_idx]
    proportions = proportions[sorted_idx]

    # 7. Hitung inertia untuk berbagai K (Elbow Method)
    inertias = []
    k_range = range(2, min(11, len(pixel_sample)))
    for ki in k_range:
        km = KMeans(n_clusters=ki, random_state=42, n_init=5, max_iter=100)
        km.fit(pixel_sample)
        inertias.append(km.inertia_)

    return colors, labels, proportions, inertias, list(k_range), pixel_sample


def plot_elbow(k_range, inertias, optimal_k):
    """Buat plot Elbow Method."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.patch.set_facecolor("#16213e")
    ax.set_facecolor("#1a1a2e")

    ax.plot(k_range, inertias, marker='o', color='#e94560',
            linewidth=2.5, markersize=8, markerfacecolor='#f5a623')

    # Tandai nilai K optimal
    if optimal_k in k_range:
        opt_idx = list(k_range).index(optimal_k)
        ax.axvline(x=optimal_k, color='#f5a623', linestyle='--', alpha=0.7)
        ax.scatter([optimal_k], [inertias[opt_idx]], s=150,
                   color='#f5a623', zorder=5)
        ax.annotate(f'K={optimal_k}\n(dipilih)',
                    xy=(optimal_k, inertias[opt_idx]),
                    xytext=(optimal_k + 0.5, inertias[opt_idx] + (max(inertias) - min(inertias)) * 0.1),
                    color='#f5a623', fontsize=9, fontweight='bold')

    ax.set_xlabel("Jumlah Cluster (K)", color='#a0aec0', fontsize=10)
    ax.set_ylabel("Inertia (WCSS)", color='#a0aec0', fontsize=10)
    ax.set_title("Elbow Method — Menentukan K Optimal", color='#eaeaea', fontsize=11, fontweight='bold')
    ax.tick_params(colors='#a0aec0')
    for spine in ax.spines.values():
        spine.set_edgecolor('#2d3748')
    ax.grid(True, color='#2d3748', linestyle='--', alpha=0.5)
    plt.tight_layout()
    return fig


def plot_pixel_scatter(pixel_sample, colors, labels, k):
    """Visualisasi distribusi pixel hasil clustering (2D projection R vs B)."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    fig.patch.set_facecolor("#16213e")
    ax.set_facecolor("#1a1a2e")

    # Plot sample pixel, warnai sesuai cluster
    scatter_colors = [np.array(colors[l]) / 255.0 for l in labels[:3000]]
    sample_plot = pixel_sample[:3000]

    ax.scatter(sample_plot[:, 0], sample_plot[:, 2],
               c=scatter_colors, s=3, alpha=0.5)

    # Plot centroid
    for i, c in enumerate(colors):
        ax.scatter(c[0], c[2], s=200,
                   color=np.array(c) / 255.0,
                   edgecolors='white', linewidth=2,
                   zorder=10)
        ax.annotate(f'C{i+1}', (c[0], c[2]),
                    textcoords="offset points", xytext=(6, 4),
                    color='white', fontsize=8, fontweight='bold')

    ax.set_xlabel("Red Channel", color='#a0aec0', fontsize=10)
    ax.set_ylabel("Blue Channel", color='#a0aec0', fontsize=10)
    ax.set_title(f"Distribusi Pixel & Centroid (K={k})", color='#eaeaea', fontsize=11, fontweight='bold')
    ax.tick_params(colors='#a0aec0')
    for spine in ax.spines.values():
        spine.set_edgecolor('#2d3748')
    ax.grid(True, color='#2d3748', linestyle='--', alpha=0.3)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
#  MAIN APP
# ─────────────────────────────────────────────

st.markdown("<h1>🎨 Color Palette Extractor</h1>", unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Ekstrak palet warna dominan dari gambar menggunakan <strong>K-Means Clustering</strong></p>',
    unsafe_allow_html=True
)

# ── Sidebar ──────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Pengaturan")
    k_value = st.slider(
        "Jumlah Warna Dominan (K)",
        min_value=2, max_value=10, value=5,
        help="K pada K-Means = jumlah cluster warna yang ingin diekstrak"
    )

    st.markdown("---")
    st.markdown("### 📖 Tentang K-Means")
    st.markdown("""
    <div class="info-box">
    <b>Cara kerja:</b><br>
    1. Setiap pixel gambar = titik data [R, G, B]<br>
    2. K-Means mencari <b>K centroid</b> yang merepresentasikan warna paling dominan<br>
    3. Iterasi: <i>assign</i> pixel ke centroid terdekat → <i>update</i> centroid → ulangi hingga konvergen
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📚 Materi Terkait")
    st.markdown("""
    <div class="info-box">
    Algoritma ini merupakan bagian dari <b>Unsupervised Learning</b>.<br><br>
    <b>Aplikasi K-Means:</b>
    <ul>
    <li>Image Segmentation ← ini!</li>
    <li>Customer Segmentation</li>
    <li>Anomaly Detection</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

# ── Upload Image ─────────────────────────────
col_upload, col_spacer = st.columns([2, 1])
with col_upload:
    uploaded_file = st.file_uploader(
        "📁 Upload gambar (JPG / PNG / WEBP)",
        type=["jpg", "jpeg", "png", "webp"]
    )

if uploaded_file is None:
    st.markdown("""
    <div style="text-align:center; padding: 3rem; color: #4a5568;">
        <div style="font-size: 4rem;">🖼️</div>
        <div style="font-size: 1.1rem; margin-top: 1rem;">Upload gambar untuk mulai mengekstrak palet warna</div>
        <div style="font-size: 0.85rem; margin-top: 0.5rem; color: #2d3748;">
            Gambar apa saja bisa: foto alam, produk, fashion, dll.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Process Image ─────────────────────────────
image = Image.open(uploaded_file)

with st.spinner("🔄 Menjalankan K-Means Clustering... sedang iterasi mencari centroid terbaik..."):
    colors, labels, proportions, inertias, k_range, pixel_sample = extract_colors(image, k_value)

# ── Layout Hasil ──────────────────────────────
st.markdown("---")
col_img, col_palette = st.columns([1.2, 1])

# Kolom kiri: Gambar asli
with col_img:
    st.markdown('<div class="section-header">📸 Gambar Input</div>', unsafe_allow_html=True)
    st.image(image, use_container_width=True)

    # Info gambar
    w, h = image.size
    st.markdown(f"""
    <div style="display:flex; gap:1rem; margin-top:0.5rem; justify-content:center;">
        <div class="metric-box" style="flex:1">
            <div style="font-size:1.4rem; font-weight:700; color:#f5a623">{w}×{h}</div>
            <div style="font-size:0.75rem; color:#a0aec0">Resolusi</div>
        </div>
        <div class="metric-box" style="flex:1">
            <div style="font-size:1.4rem; font-weight:700; color:#f5a623">{w*h:,}</div>
            <div style="font-size:0.75rem; color:#a0aec0">Total Pixel</div>
        </div>
        <div class="metric-box" style="flex:1">
            <div style="font-size:1.4rem; font-weight:700; color:#f5a623">{k_value}</div>
            <div style="font-size:0.75rem; color:#a0aec0">Cluster K</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Kolom kanan: Palet warna
with col_palette:
    st.markdown('<div class="section-header">🎨 Palet Warna Dominan</div>', unsafe_allow_html=True)

    # Palette bar (blok warna penuh)
    palette_html = '<div style="display:flex; border-radius:12px; overflow:hidden; height:60px; margin-bottom:1.2rem; box-shadow: 0 4px 20px rgba(0,0,0,0.4);">'
    for color, prop in zip(colors, proportions):
        hex_val = rgb_to_hex(color)
        palette_html += f'<div style="flex:{prop:.3f}; background:{hex_val};"></div>'
    palette_html += '</div>'
    st.markdown(palette_html, unsafe_allow_html=True)

    # Detail tiap warna
    for i, (color, prop) in enumerate(zip(colors, proportions)):
        hex_val = rgb_to_hex(color)
        text_col = get_text_color(color)
        r, g, b = int(color[0]), int(color[1]), int(color[2])

        st.markdown(f"""
        <div style="display:flex; align-items:center; gap:14px; margin-bottom:10px;
                    background:rgba(255,255,255,0.04); border-radius:10px; padding:10px;">
            <div style="width:50px; height:50px; border-radius:8px; background:{hex_val};
                        box-shadow:0 2px 8px rgba(0,0,0,0.3); flex-shrink:0;"></div>
            <div style="flex:1;">
                <div style="font-weight:700; font-size:1rem; color:#eaeaea;">
                    Warna #{i+1}
                    <span class="hex-badge" style="margin-left:6px;">{hex_val}</span>
                </div>
                <div style="font-size:0.8rem; color:#a0aec0; margin-top:3px;">
                    RGB({r}, {g}, {b}) &nbsp;|&nbsp; {prop*100:.1f}% pixel
                </div>
                <div style="height:6px; border-radius:3px; margin-top:6px;
                            background:linear-gradient(90deg, {hex_val} {prop*100:.0f}%, rgba(255,255,255,0.1) 0%);">
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Visualisasi K-Means ───────────────────────
st.markdown("---")
st.markdown('<div class="section-header">📊 Visualisasi Proses K-Means</div>', unsafe_allow_html=True)

col_elbow, col_scatter = st.columns(2)

with col_elbow:
    st.markdown("**Elbow Method** — Menentukan K Optimal")
    st.markdown("""
    <div class="info-box">
    Grafik ini menunjukkan <i>inertia</i> (total jarak pixel ke centroid-nya) 
    untuk berbagai nilai K. Titik "siku" (elbow) adalah K yang paling optimal — 
    penambahan K setelah titik ini tidak lagi signifikan mengurangi inertia.
    </div>
    """, unsafe_allow_html=True)
    fig_elbow = plot_elbow(k_range, inertias, k_value)
    st.pyplot(fig_elbow, use_container_width=True)
    plt.close(fig_elbow)

with col_scatter:
    st.markdown("**Scatter Plot Pixel** — Distribusi Cluster")
    st.markdown("""
    <div class="info-box">
    Setiap titik = satu pixel (diproyeksikan ke dimensi Red vs Blue). 
    Warna titik sesuai cluster-nya. Lingkaran besar berlabel C1–C5 adalah 
    <b>centroid</b> hasil akhir K-Means.
    </div>
    """, unsafe_allow_html=True)
    fig_scatter = plot_pixel_scatter(pixel_sample, colors, labels, k_value)
    st.pyplot(fig_scatter, use_container_width=True)
    plt.close(fig_scatter)

# ── Segmented Image ───────────────────────────
st.markdown("---")
st.markdown('<div class="section-header">🖼️ Gambar Tersegmentasi (Hasil K-Means)</div>', unsafe_allow_html=True)

st.markdown("""
<div class="info-box">
Gambar di bawah adalah hasil dari K-Means: setiap pixel digantikan dengan warna centroid 
cluster-nya. Ini adalah bentuk nyata dari <b>Image Segmentation</b> menggunakan K-Means 
sebagaimana disebutkan di slide materi.
</div>
""", unsafe_allow_html=True)

# Buat gambar tersegmentasi
with st.spinner("Membuat gambar tersegmentasi..."):
    img_array = np.array(image.convert("RGB"))
    orig_shape = img_array.shape
    pixels_full = img_array.reshape(-1, 3).astype(float)

    # Assign setiap pixel ke centroid terdekat
    km_full = KMeans(n_clusters=k_value, random_state=42, n_init=10)
    km_full.fit(pixel_sample)
    full_labels = km_full.predict(pixels_full)

    # Ganti pixel dengan warna centroid
    segmented = colors[full_labels].reshape(orig_shape).astype(np.uint8)
    seg_image = Image.fromarray(segmented)

col_orig, col_seg = st.columns(2)
with col_orig:
    st.markdown("**Gambar Asli**")
    st.image(image, use_container_width=True)
with col_seg:
    st.markdown(f"**Gambar Tersegmentasi (K={k_value})**")
    st.image(seg_image, use_container_width=True)

# ── Download ──────────────────────────────────
st.markdown("---")
col_dl1, col_dl2 = st.columns(2)

with col_dl1:
    # Download palet sebagai gambar
    palette_img = Image.new("RGB", (500, 100))
    seg_w = 500 // k_value
    for i, color in enumerate(colors):
        block = Image.new("RGB", (seg_w, 100), tuple(int(c) for c in color))
        palette_img.paste(block, (i * seg_w, 0))

    buf = io.BytesIO()
    palette_img.save(buf, format="PNG")
    st.download_button(
        label="⬇️ Download Palet Warna (PNG)",
        data=buf.getvalue(),
        file_name="color_palette.png",
        mime="image/png",
        use_container_width=True
    )

with col_dl2:
    # Download hex codes sebagai teks
    hex_text = "\n".join([
        f"Warna #{i+1}: {rgb_to_hex(c)} | RGB({int(c[0])}, {int(c[1])}, {int(c[2])}) | {p*100:.1f}%"
        for i, (c, p) in enumerate(zip(colors, proportions))
    ])
    st.download_button(
        label="⬇️ Download Kode Warna (TXT)",
        data=hex_text,
        file_name="color_codes.txt",
        mime="text/plain",
        use_container_width=True
    )

# ── Footer ────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#4a5568; font-size:0.8rem; padding:1rem;">
    🎨 Color Palette Extractor &nbsp;|&nbsp; K-Means Clustering &nbsp;|&nbsp; 
    Artificial Intelligence — Pertemuan #11 &nbsp;|&nbsp; 2026
</div>
""", unsafe_allow_html=True)
