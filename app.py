import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from PIL import Image

# --- Konfigurasi Halaman ---
st.set_page_config(layout="wide", page_title="Analisis Tekstur Citra")

st.title("🔍 Analisis Tekstur Citra Digital")
st.markdown("Program ini mendeteksi fitur tekstur menggunakan **LBP**, **GLCM**, dan **Fourier Transform**.")

# --- Fungsi Helper ---
def load_image(image_file):
    img = Image.open(image_file)
    return np.array(img)

def to_grayscale(image):
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image

# --- Sidebar ---
st.sidebar.header("Pengaturan")
uploaded_file = st.sidebar.file_uploader("Upload Citra", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Load dan Preprocessing
    original_image = load_image(uploaded_file)
    gray_image = to_grayscale(original_image)
    
    # Tampilkan Citra Asli
    col1, col2 = st.columns(2)
    with col1:
        st.image(original_image, caption="Citra Asli", use_container_width=True)
    with col2:
        st.image(gray_image, caption="Citra Grayscale (Input)", use_container_width=True, clamp=True, channels='GRAY')

    st.write("---")

    # Tabs untuk metode yang berbeda
    tab1, tab2, tab3 = st.tabs(["1. Local Binary Pattern (LBP)", "2. GLCM", "3. Fourier Transform"])

    # === TAB 1: LOCAL BINARY PATTERN (LBP) ===
    with tab1:
        st.header("Local Binary Pattern (LBP)")
        st.caption("LBP mengonversi setiap piksel berdasarkan perbandingan dengan tetangganya.")
        
        # Parameter LBP
        radius = st.slider("Radius LBP", 1, 5, 1)
        n_points = 8 * radius
        
        # Hitung LBP
        lbp = local_binary_pattern(gray_image, n_points, radius, method="uniform")
        
        c1, c2 = st.columns([1, 1])
        with c1:
            st.image(lbp, caption=f"Hasil Visualisasi LBP (Radius={radius})", clamp=True, use_container_width=True)
            plt.figure(figsize=(6,4))
            plt.hist(lbp.ravel(), bins=int(lbp.max() + 1), range=(0, int(lbp.max() + 1)))
            plt.title("Histogram LBP")
            st.pyplot(plt)

        with c2:
            st.subheader("Representasi Matriks LBP")
            st.info("Menampilkan cuplikan 10x10 piksel dari pojok kiri atas.")
            st.write(lbp[0:10, 0:10])
            
            with st.expander("Lihat Statistik Matriks LBP"):
                st.write(f"Rata-rata: {np.mean(lbp):.2f}")
                st.write(f"Deviasi Standar: {np.std(lbp):.2f}")

    # === TAB 2: GLCM (Gray-Level Co-occurrence Matrix) ===
    with tab2:
        st.header("Gray-Level Co-occurrence Matrix (GLCM)")
        st.caption("GLCM menghitung seberapa sering pasangan piksel dengan nilai tertentu muncul.")
        
        # Parameter GLCM
        dist = st.slider("Jarak Piksel (Distance)", 1, 10, 1)
        angle_choice = st.selectbox("Sudut (Radian)", options=[0, np.pi/4, np.pi/2, 3*np.pi/4], 
                                    format_func=lambda x: f"{int(np.degrees(x))}°")
        
        # Hitung GLCM (Menggunakan scikit-image)
        # Kita menggunakan level 256 untuk citra 8-bit
        glcm = graycomatrix(gray_image, distances=[dist], angles=[angle_choice], levels=256, symmetric=True, normed=True)
        
        # Ekstraksi Fitur Tekstur
        contrast = graycoprops(glcm, 'contrast')[0, 0]
        dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
        homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
        energy = graycoprops(glcm, 'energy')[0, 0]
        correlation = graycoprops(glcm, 'correlation')[0, 0]
        
        c1, c2 = st.columns([1, 1])
        
        with c1:
            st.subheader("Fitur Statistik GLCM")
            st.table({
                "Properti": ["Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation"],
                "Nilai": [contrast, dissimilarity, homogeneity, energy, correlation]
            })

        with c2:
            st.subheader("Matriks GLCM (Raw)")
            st.write(f"Ukuran Matriks: {glcm.shape[0]} x {glcm.shape[1]}")
            
            # Tampilkan matriks sebagai heatmap interaktif (hanya bagian non-zero yang signifikan agar tidak berat)
            if st.checkbox("Tampilkan Heatmap Matriks (Bisa lambat untuk citra kompleks)"):
                fig, ax = plt.subplots()
                # Kita squeeze untuk membuang dimensi extra dari scikit-image (karena dist & angle cuma 1)
                im = ax.imshow(np.squeeze(glcm), cmap='hot', interpolation='nearest')
                plt.colorbar(im)
                st.pyplot(fig)
            
            with st.expander("Lihat Nilai Matriks (Cuplikan Non-Zero)"):
                # Menampilkan subset matriks agar browser tidak crash
                st.write("Menampilkan cuplikan 15x15 dari pojok kiri atas matriks korelasi:")
                st.dataframe(np.squeeze(glcm)[0:15, 0:15])

    # === TAB 3: FOURIER TRANSFORM ===
    with tab3:
        st.header("Fourier Transform (FFT)")
        st.caption("Mengubah domain spasial ke domain frekuensi untuk melihat pola periodik.")
        
        # Hitung FFT
        dft = np.fft.fft2(gray_image)
        dft_shift = np.fft.fftshift(dft)
        
        # Menghitung Magnitude Spectrum (Skala Logaritma agar terlihat)
        magnitude_spectrum = 20 * np.log(np.abs(dft_shift) + 1e-9)
        
        c1, c2 = st.columns([1, 1])
        
        with c1:
            st.subheader("Magnitude Spectrum")
            st.image(magnitude_spectrum, caption="Spectrum Frekuensi (Pusat = Frekuensi Rendah)", 
                     clamp=True, use_container_width=True) # Normalize for display
            
            # Plot 3D surface (opsional, visualisasi bagus)
            if st.checkbox("Tampilkan Plot 3D Spectrum"):
                h, w = magnitude_spectrum.shape
                Y, X = np.meshgrid(range(w), range(h))
                fig = plt.figure(figsize=(8, 6))
                ax = fig.add_subplot(111, projection='3d')
                ax.plot_surface(X, Y, magnitude_spectrum, cmap='viridis')
                st.pyplot(fig)

        with c2:
            st.subheader("Matriks Magnitude")
            st.info("Nilai ini merepresentasikan kekuatan frekuensi pada koordinat tersebut.")
            
            # Ambil pusat matriks (Frekuensi rendah)
            center_y, center_x = magnitude_spectrum.shape[0]//2, magnitude_spectrum.shape[1]//2
            roi_size = 5
            
            st.write(f"Cuplikan Matriks (Pusat Spectrum {roi_size*2}x{roi_size*2}):")
            st.write(magnitude_spectrum[center_y-roi_size:center_y+roi_size, center_x-roi_size:center_x+roi_size])

else:
    st.info("Silakan upload citra di sidebar sebelah kiri untuk memulai.")