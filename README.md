# 📷 OpenCV Cam Scanner

> A Python-based document scanner that mimics the **CamScanner** app — converts any angled photo of a document into a clean, flat, black & white scanned output using **OpenCV** and **Computer Vision** techniques.

---

## 🎯 What It Does

Take a **real-world photo** of a document (receipt, invoice, assignment, ID card) — even if it's tilted, on a table, with a messy background — and this project will:

- ✅ Detect the document boundary automatically
- ✅ Correct the perspective (make it flat/top-down)
- ✅ Apply adaptive thresholding for a clean **black & white scan**
- ✅ Save the final scanned image to disk

---

## 🖼️ Output Preview

### Full Pipeline — All 6 Steps
![Pipeline Visualization](output/pipeline_visualization.png)

### Final Scanned Document (B&W)
![Scanned Output](output/scanned_bw.jpg)

---

## ⚙️ How It Works — Pipeline

```
📸 Input Image (angled document photo)
        │
        ▼
   1. LOAD & RESIZE        → Standardize to 1500×800px
        │
        ▼
   2. GRAYSCALE + BLUR     → Remove noise (Gaussian Blur 5×5)
        │
        ▼
   3. CANNY EDGE DETECT    → Find document edges (thresh: 75, 200)
        │
        ▼
   4. CONTOUR DETECTION    → Find largest 4-sided polygon (the document)
        │
        ▼
   5. PERSPECTIVE WARP     → Flatten document to top-down rectangle
        │
        ▼
   6. ADAPTIVE THRESHOLD   → Convert to clean black & white
        │
        ▼
   💾 Save Output           → warped_color.jpg + scanned_bw.jpg
```

---

## 📁 Project Structure

```
DAY 7 Cam Scanner/
│
├── Cam_Scanner.ipynb           # Full Jupyter Notebook (step-by-step)
├── cam_scanner_standalone.py   # Standalone Python script
├── images (1).jpg              # Sample input image
│
└── output/
    ├── pipeline_visualization.png   # All 6 steps side-by-side
    ├── warped_color.jpg             # Perspective-corrected (color)
    └── scanned_bw.jpg              # Final B&W scanned document
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/opencv-cam-scanner.git
cd opencv-cam-scanner
```

### 2. Install Dependencies
```bash
pip install opencv-python matplotlib numpy
```

### 3. Run the Scanner

**Option A — Standalone Script (Recommended)**
```bash
python cam_scanner_standalone.py
```

**Option B — Jupyter Notebook**
```bash
jupyter notebook Cam_Scanner.ipynb
```

### 4. Use Your Own Image
Edit `cam_scanner_standalone.py` line:
```python
img_path = "your_document_photo.jpg"
```

---

## 🔧 Key OpenCV Functions Used

| Function | Purpose |
|----------|---------|
| `cv2.GaussianBlur()` | Remove noise from image |
| `cv2.Canny()` | Detect edges in image |
| `cv2.findContours()` | Find all shapes/boundaries |
| `cv2.approxPolyDP()` | Approximate contour to polygon |
| `cv2.getPerspectiveTransform()` | Compute warp matrix from 4 points |
| `cv2.warpPerspective()` | Apply perspective correction |
| `cv2.adaptiveThreshold()` | Create clean B&W scanned look |

---

## 📦 Requirements

```
opencv-python >= 4.0
numpy >= 1.21
matplotlib >= 3.5
```

---

## 💡 Tips for Best Results

- 📸 Use a **high-resolution photo** (1MP+) for better edge detection
- 💡 Good **lighting** helps Canny detect edges clearly
- 🖤 Place document on a **dark/contrasting background**
- 📐 Less tilt = better perspective correction

---

## 🧠 Concepts Learned

- Image preprocessing (grayscale, blur)
- Edge detection with Canny algorithm
- Contour detection and filtering
- Polygon approximation (`approxPolyDP`)
- Perspective transform (Homography)
- Adaptive thresholding

---

## 📌 Part of 7-Day OpenCV Projects Challenge

This is **Day 7** of a 7-day Computer Vision project series using OpenCV and Python.

| Day | Project |
|-----|---------|
| Day 1 | ... |
| Day 2 | ... |
| Day 5 | Digit Recognition |
| **Day 7** | **Cam Scanner ← You are here** |

---

## 📄 License

MIT License — free to use and modify.

---

*Built with OpenCV + Python*
