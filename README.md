# Cardiac CT Segmentation (ImageCHD)

I built this project to segment cardiac structures from contrast-enhanced CT scans using a 2D U-Net in PyTorch. The dataset is **ImageCHD**, which contains 110 3D patient volumes.

## What Happened During Training

On my first run, the model struggled badly and stayed stuck around **0.29 Dice** with unstable spikes. At first I thought the network was too small, so I checked the actual PNG slices I fed into it — and they were basically blown-out white images.

Looking into the raw `.nii.gz` values showed why:
- **Min:** `0.0`
- **Max:** `4095.0`
- **Median:** `978.0`

The raw scans had a **+1024 offset** compared to standard Hounsfield Units. Subtracting `1024` first and switching to a wider cardiac window (`WL=100, WW=800`) fixed the contrast immediately.

| Run | Preprocessing | Best Val Dice | Best Val IoU |
| :--- | :--- | :---: | :---: |
| First try (v1) | `WL=40, WW=400` (raw offset) | 0.2949 | 0.1929 |
| **Final (v3)** | **`x - 1024`, `WL=100, WW=800`** | **0.7450** | **0.6403** |

![Validation Results](results_comparison_v3.png)
*Left: CT slice (512×512) | Middle: Ground truth | Right: Model prediction*

## Setup & Training Details
- **Dataset:** ImageCHD (110 paired `_image.nii.gz` / `_label.nii.gz` volumes)
- **Split (by patient, to avoid leakage):** 8,592 train / 2,008 val / 1,893 test slices
- **Slices:** Every 2nd axial slice with at least 100 foreground pixels, resized to 512×512
- **Model:** 3-level 2D U-Net (`32 -> 64 -> 128`), BatchNorm, bilinear upsampling
- **Loss & Optimizer:** `0.5 * BCE + 0.5 * Dice`, Adam (`lr=1e-4`), batch size `8`, `15` epochs
- **GPU:** NVIDIA L4 (Google Colab)

## Run the Demo Locally

I also put together a small Streamlit app (`app.py`) where you can upload a 512×512 CT slice, adjust the threshold, and view both the mask and an overlay.

```bash
pip install -r requirements.txt
streamlit run app.py
