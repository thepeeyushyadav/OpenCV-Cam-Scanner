"""
cam_scanner_standalone.py
--------------------------
Complete Cam Scanner pipeline – standalone Python script.
Works locally (no Jupyter needed).
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')   # non-interactive backend (saves to file)
import matplotlib.pyplot as plt
import cv2

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')

# ── 1. Load image ────────────────────────────────────────────────────────────
img_path = "images (1).jpg"
if not os.path.exists(img_path):
    raise FileNotFoundError(f"Image not found: {img_path}")

img_bgr = cv2.imread(img_path)
img_rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
print(f"[1] Loaded image: {img_rgb.shape}")

# ── 2. Resize ─────────────────────────────────────────────────────────────────
orig = cv2.resize(img_rgb, (1500, 800))
print(f"[2] Resized to: {orig.shape}")

# ── 3. Grayscale + GaussianBlur ───────────────────────────────────────────────
gray    = cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
print("[3] Grayscale + Blur done")

# ── 4. Canny Edge Detection ───────────────────────────────────────────────────
edged = cv2.Canny(blurred, 75, 200)
print("[4] Canny edges computed")

# ── 5. Contour Detection – find the document boundary ─────────────────────────
contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)

target = None
MIN_AREA = orig.shape[0] * orig.shape[1] * 0.05   # at least 5% of image area

for c in contours:
    area = cv2.contourArea(c)
    if area < MIN_AREA:
        break  # contours are sorted by area, so no point continuing
    for epsilon_factor in [0.02, 0.03, 0.05, 0.08]:
        p      = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, epsilon_factor * p, True)
        if len(approx) == 4:
            target = approx
            print(f"[5] Found 4-sided contour (area={area:.0f}, eps={epsilon_factor})")
            break
    if target is not None:
        break

if target is None:
    print("[5] WARNING: No good 4-sided contour found – using full image corners")
    h, w   = orig.shape[:2]
    target = np.array(
        [[10, 10], [w-10, 10], [w-10, h-10], [10, h-10]],
        dtype=np.float32
    ).reshape(4, 1, 2)

# ── 6. Reorder Corner Points ──────────────────────────────────────────────────
def reorder(h):
    """Reorder 4 corner points to: top-left, top-right, bottom-right, bottom-left."""
    if h.shape == (4, 1, 2):
        h = h.reshape((4, 2))
    h = h.astype(np.float32)
    hnew = np.zeros((4, 2), dtype=np.float32)
    s         = h.sum(axis=1)
    hnew[0]   = h[np.argmin(s)]    # top-left      (smallest x+y)
    hnew[2]   = h[np.argmax(s)]    # bottom-right   (largest x+y)
    diff      = np.diff(h, axis=1)
    hnew[1]   = h[np.argmin(diff)] # top-right      (smallest x-y)
    hnew[3]   = h[np.argmax(diff)] # bottom-left    (largest x-y)
    return hnew

pts_src = reorder(target)
print(f"[6] Reordered corners:\n{pts_src}")

# ── 7. Perspective Transform ──────────────────────────────────────────────────
tl, tr, br, bl = pts_src

max_width  = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
max_height = int(max(np.linalg.norm(br - tr), np.linalg.norm(bl - tl)))

# Safety check – if document seems too thin, use full-image warp
if max_width < 100 or max_height < 100:
    print("[7] WARNING: Computed size too small, using full image warp")
    h, w       = orig.shape[:2]
    max_width  = w
    max_height = h
    pts_src = np.array(
        [[10, 10], [w-10, 10], [w-10, h-10], [10, h-10]],
        dtype=np.float32
    )
    tl, tr, br, bl = pts_src

print(f"[7] Output document size: {max_width} x {max_height}")

pts_dst = np.array([
    [0,         0          ],
    [max_width, 0          ],
    [max_width, max_height ],
    [0,         max_height ]
], dtype=np.float32)

M      = cv2.getPerspectiveTransform(pts_src, pts_dst)
warped = cv2.warpPerspective(orig, M, (max_width, max_height))
print(f"[7] Warped image shape: {warped.shape}")

# ── 8. Adaptive Threshold ─────────────────────────────────────────────────────
warped_gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
scanned = cv2.adaptiveThreshold(
    warped_gray, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    blockSize=11, C=10
)
print(f"[8] Scanned (B&W) shape: {scanned.shape}")

# ── 9. Save Outputs ───────────────────────────────────────────────────────────
os.makedirs("output", exist_ok=True)

cv2.imwrite("output/warped_color.jpg",
            cv2.cvtColor(warped, cv2.COLOR_RGB2BGR))
print("Saved: output/warped_color.jpg")

cv2.imwrite("output/scanned_bw.jpg", scanned)
print("Saved: output/scanned_bw.jpg")

# ── 10. Visualize & Save Pipeline ────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

steps = [
    (orig,    "1. Original (Resized)",   None),
    (gray,    "2. Grayscale",            "gray"),
    (blurred, "3. Gaussian Blur",        "gray"),
    (edged,   "4. Canny Edge Detection", "gray"),
    (warped,  "5. Perspective Warp",     None),
    (scanned, "6. Scanned (B&W)",        "gray"),
]

for ax, (img_s, title, cmap) in zip(axes.flat, steps):
    ax.imshow(img_s, cmap=cmap)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
    ax.axis("off")

plt.suptitle("Cam Scanner - Full Pipeline Results", fontsize=17, fontweight="bold")
plt.tight_layout()
plt.savefig("output/pipeline_visualization.png", dpi=120, bbox_inches="tight")
print("Saved: output/pipeline_visualization.png")
plt.close()

print()
print("=" * 52)
print("      CAM SCANNER - Pipeline Summary")
print("=" * 52)
print(f"  Input image        : {img_path}")
print(f"  Original size      : {img_rgb.shape[1]} x {img_rgb.shape[0]}")
print(f"  Resized to         : {orig.shape[1]} x {orig.shape[0]}")
print(f"  Document corners:")
for i, label in enumerate(["top-left", "top-right", "bottom-right", "bottom-left"]):
    print(f"    {label:15s}: {pts_src[i].tolist()}")
print(f"  Warped doc size    : {max_width} x {max_height}")
print(f"  Scanned output     : {scanned.shape[1]} x {scanned.shape[0]}")
print("=" * 52)
print("[OK] ALL DONE!")
