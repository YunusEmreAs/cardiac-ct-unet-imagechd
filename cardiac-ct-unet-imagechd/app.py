import streamlit as st
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

IMG_SIZE = 512
MODEL_PATH = "unet_cardiac_512_v3.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

st.set_page_config(
    page_title="Cardiac CT Segmentation (2D U-Net)",
    page_icon="🫀",
    layout="wide",
)

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)

class SimpleUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1):
        super().__init__()
        self.d1 = DoubleConv(in_ch, 32)
        self.d2 = DoubleConv(32, 64)
        self.d3 = DoubleConv(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.u2 = DoubleConv(128 + 64, 64)
        self.u1 = DoubleConv(64 + 32, 32)
        self.final = nn.Conv2d(32, out_ch, 1)

    def forward(self, x):
        c1 = self.d1(x)
        c2 = self.d2(self.pool(c1))
        c3 = self.d3(self.pool(c2))
        x = self.u2(torch.cat([self.up(c3), c2], dim=1))
        x = self.u1(torch.cat([self.up(x), c1], dim=1))
        return torch.sigmoid(self.final(x))

@st.cache_resource
def load_model():
    model = SimpleUNet(1, 1).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model

def predict(image: Image.Image, model, threshold: float = 0.5):
    orig = image.convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    arr = np.array(orig, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = model(tensor).squeeze().cpu().numpy()

    mask = (pred > threshold).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask, mode="L").convert("RGB")

    # Kırmızı yarı saydam bindirme (overlay)
    overlay_np = np.array(orig.convert("RGB"), dtype=np.float32)
    red = np.zeros_like(overlay_np)
    red[:, :, 0] = 255
    m_bool = mask > 0
    overlay_np[m_bool] = overlay_np[m_bool] * 0.55 + red[m_bool] * 0.45
    overlay_img = Image.fromarray(overlay_np.astype(np.uint8))

    return orig, mask_img, overlay_img

st.title("🫀 Cardiac CT Segmentation with 2D U-Net")
st.markdown(
    "Trained on **110 patient cases** from the **ImageCHD** dataset "
    "(**12,493 slices**, 512×512). **Best Validation Dice:** `0.7450` | **IoU:** `0.6403`."
)

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Prediction Threshold", 0.1, 0.9, 0.5, 0.05)
    st.markdown("---")
    st.caption(
        "Preprocessing fix: corrected a +1024 HU intensity offset (`x - 1024`) "
        "and applied cardiac CT windowing (`WL=100, WW=800`)."
    )

uploaded = st.file_uploader(
    "Upload a 2D Cardiac CT Slice (PNG / JPG)",
    type=["png", "jpg", "jpeg"],
)

if uploaded is not None:
    model = load_model()
    img = Image.open(uploaded)
    orig, mask_img, overlay_img = predict(img, model, threshold=threshold)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(orig, caption="Input CT Slice (512×512)", use_container_width=True)
    with col2:
        st.image(mask_img, caption="Predicted Mask", use_container_width=True)
    with col3:
        st.image(overlay_img, caption="Overlay Visualization", use_container_width=True)
else:
    st.info("Upload a preprocessed 512×512 cardiac CT slice to run segmentation.")
