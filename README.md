# Image Quantize Pro: High-Performance Image Segmentation Engine

![Python](https://img.shields.io/badge/Python-3.9-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Numba](https://img.shields.io/badge/Numba-JIT_Optimized-00A3E0?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)

**Image Quantize Pro** is a high-performance image quantization tool engineered for computational data science. It uses a custom **K-Means Clustering algorithm** optimized with **Numba JIT (Just-In-Time) compilation** to perform real-time color segmentation on high-resolution images.

Unlike standard libraries, this engine implements the clustering logic from scratch, utilizing **vectorized Euclidean distance calculations** to achieve near-C++ execution speeds.

---

## 🚀 Key Features

* **High-Performance Engine:** Custom K-Means implementation optimized with `numba.jit(nopython=True)`, achieving **50x-100x speedup** over standard Python loops.
* **Palette Extraction:** Automatically extracts dominant hex codes for design workflows.
* **Real-Time Benchmarking:** Live display of processing time and compression ratios.
* **Interactive UI:** Full-stack web application built with Streamlit.
* **Containerized:** Fully Dockerized for consistent deployment across environments.

---

## 🛠️ Technical Architecture

### The Optimization Strategy (Vectorization + JIT)
The core bottleneck of K-Means is calculating the distance between every pixel ($N$) and every centroid ($K$).
* **Naive Approach:** Nested loops in Python $\rightarrow$ $O(N \cdot K \cdot D)$ operations. Slow.
* **Quantize Pro Approach:**
    1.  **Vectorization:** We avoid Python loops by structuring data as NumPy arrays.
    2.  **JIT Compilation:** We use `@jit(nopython=True)` to compile the distance calculation function into **LLVM machine code** at runtime.



### Code Snippet (The Engine)
```python
@jit(nopython=True)
def compute_distances_optimized(X, centroids):
    # compiled to machine code for C-like performance
    n_samples = X.shape[0]
    n_clusters = centroids.shape[0]
    distances = np.zeros((n_samples, n_clusters))
    # ... (optimized logic)
    return distances

## 🔬 Computational Analysis

The repository includes a Jupyter Notebook (`analysis.ipynb`) containing rigorous performance benchmarks and hyperparameter tuning.

**Key Findings:**
* **Performance:** The Numba-optimized engine achieves a **~50x - 100x speedup** compared to standard iterative Python implementation.
* **Vectorization:** Comparisons demonstrate how memory layout and broadcasting (NumPy) versus JIT compilation (Numba) impact execution time on high-dimensional image data.
* **Optimization:** Includes an "Elbow Method" analysis to mathematically determine the optimal number of clusters ($K$) for minimal quantization error.