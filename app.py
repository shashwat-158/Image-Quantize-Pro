import streamlit as st
import numpy as np
from PIL import Image
import time
from src.engine import KMeansEngine

st.set_page_config(page_title="Image Quantize Pro", layout="wide")

st.title("🎨 High-Performance Image Quantization Engine")
st.markdown("""
**Tech Stack:** Python | Streamlit | NumPy | Numba (JIT)
""")

# Sidebar
st.sidebar.header("Configuration")
uploaded_file = st.sidebar.file_uploader("Upload an Image", type=['jpg', 'png', 'jpeg'])
k_colors = st.sidebar.slider("Number of Colors (K)", min_value=2, max_value=32, value=8)
max_iters = st.sidebar.slider("Max Iterations", 10, 100, 50)

def process_image(image_file, k, iters):
    # Load and preprocess
    img = Image.open(image_file)
    img = img.convert('RGB')
    img_np = np.array(img)
    original_shape = img_np.shape
    
    # Flatten: (H, W, 3) -> (N, 3)
    pixel_data = img_np.reshape(-1, 3) / 255.0
    
    # Run Engine
    engine = KMeansEngine(k=k, max_iters=iters)
    
    start_time = time.time()
    centroids, labels = engine.fit(pixel_data)
    end_time = time.time()
    
    # Reconstruct
    quantized_pixels = centroids[labels]
    quantized_img = quantized_pixels.reshape(original_shape)
    
    # Convert back to uint8 for display
    quantized_img_uint8 = (quantized_img * 255).astype(np.uint8)
    
    return img_np, quantized_img_uint8, centroids, (end_time - start_time)

if uploaded_file is not None:
    # Processing state
    with st.spinner('Running K-Means Engine (Numba Optimized)...'):
        original, result, centroids, duration = process_image(uploaded_file, k_colors, max_iters)

    # --- Metrics Section ---
    col1, col2, col3 = st.columns(3)
    col1.metric("Processing Time", f"{duration:.4f} s", "Numba JIT Active")
    col2.metric("Original Size", f"{original.nbytes / 1024 / 1024:.2f} MB")
    
    # Theoretical compression: (Labels * 1 byte) + (Palette * 3 bytes) vs (Pixels * 3 bytes)
    compressed_size = (original.shape[0] * original.shape[1] * 1) + (k_colors * 3)
    compression_ratio = (1 - (compressed_size / original.nbytes)) * 100
    col3.metric("Theoretical Compression", f"{compression_ratio:.1f}%")

    # --- Visual Comparison ---
    st.subheader("Visual Analysis")
    img_col1, img_col2 = st.columns(2)
    
    with img_col1:
        st.image(original, caption="Original Image", use_column_width=True)
    
    with img_col2:
        st.image(result, caption=f"Quantized Image (K={k_colors})", use_column_width=True)

    # --- Palette Extraction ---
    st.subheader("Extracted Color Palette (Hex Codes)")
    
    # Convert centroids to hex
    hex_colors = []
    columns = st.columns(k_colors)
    for idx, color in enumerate(centroids):
        # Color is in 0-1 range, convert to 0-255
        c = (color * 255).astype(int)
        hex_code = '#{:02x}{:02x}{:02x}'.format(*c)
        hex_colors.append(hex_code)
        
        # Display color block
        with columns[idx % len(columns)]:
            st.color_picker(f"Color {idx+1}", hex_code, disabled=True)
            st.code(hex_code)

else:
    st.info("Please upload an image to begin.")