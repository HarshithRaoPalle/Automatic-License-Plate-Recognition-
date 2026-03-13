import streamlit as st
import cv2
import numpy as np
import time
import torch
import base64
from ultralytics import RTDETR
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Fusion ALPR • Transformer Suite",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

DOC_PATH = "documentation.pdf"          # <-- keep documentation.pdf in same folder as vision.py
DETECTOR_PATH = "My_Custom_Fusion_Model.pt"

# -------------------- PREMIUM THEME CSS --------------------
st.markdown(
    """
    <style>
    /* App background */
    .stApp{
        background: radial-gradient(1200px 600px at 10% 10%, rgba(63,94,251,0.18), transparent 60%),
                    radial-gradient(1200px 600px at 90% 20%, rgba(252,70,107,0.14), transparent 55%),
                    linear-gradient(180deg, #0b1220 0%, #070b14 100%);
        color: #e6e6e6;
    }

    /* Hide Streamlit chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Sidebar styling */
    section[data-testid="stSidebar"]{
        background: rgba(255,255,255,0.04);
        border-right: 1px solid rgba(255,255,255,0.08);
        backdrop-filter: blur(14px);
    }

    /* Make default containers look like cards */
    .glass{
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 18px;
        padding: 18px 18px 10px 18px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.35);
        backdrop-filter: blur(14px);
    }

    .title{
        font-size: 42px;
        font-weight: 800;
        letter-spacing: -0.5px;
        line-height: 1.1;
        margin: 0;
    }

    .subtitle{
        font-size: 15px;
        opacity: 0.85;
        margin-top: 6px;
        margin-bottom: 0;
    }

    .pill{
        display:inline-flex;
        align-items:center;
        gap:8px;
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 13px;
        font-weight: 600;
        border: 1px solid rgba(255,255,255,0.12);
        background: rgba(255,255,255,0.05);
        margin-right: 8px;
    }

    .dot{
        width:10px; height:10px; border-radius:50%;
        display:inline-block;
        background: #22c55e;
        box-shadow: 0 0 18px rgba(34,197,94,0.55);
    }
    .dot-warn{
        background:#f59e0b;
        box-shadow: 0 0 18px rgba(245,158,11,0.45);
    }

    .kpi{
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 16px;
        padding: 14px 14px 12px 14px;
    }
    .kpi-label{
        font-size: 12px;
        opacity: 0.8;
        margin: 0;
    }
    .kpi-value{
        font-size: 26px;
        font-weight: 800;
        margin: 0;
        margin-top: 2px;
        letter-spacing: -0.3px;
    }
    .kpi-sub{
        font-size: 12px;
        opacity: 0.75;
        margin: 0;
        margin-top: 4px;
    }

    .plate{
        border-radius: 18px;
        border: 1px solid rgba(255,255,255,0.10);
        background: linear-gradient(135deg, rgba(34,197,94,0.18), rgba(255,255,255,0.02));
        padding: 18px;
    }
    .plate-text{
        font-size: 54px;
        font-weight: 900;
        letter-spacing: 3px;
        margin: 0;
        color: #c7ffd6;
        text-shadow: 0 0 24px rgba(34,197,94,0.25);
    }
    .plate-hint{
        margin-top: 10px;
        font-size: 13px;
        opacity: 0.8;
    }

    /* Buttons */
    .stButton>button{
        border-radius: 14px;
        padding: 10px 14px;
        border: 1px solid rgba(255,255,255,0.16);
        background: rgba(255,255,255,0.06);
        color: #fff;
        font-weight: 700;
    }
    .stButton>button:hover{
        transform: translateY(-1px);
        border-color: rgba(255,255,255,0.25);
        background: rgba(255,255,255,0.09);
    }

    /* Docs button (HTML) */
    .docs-btn{
        display:inline-flex;
        align-items:center;
        gap:10px;
        padding:10px 14px;
        border-radius:14px;
        border: 1px solid rgba(255,255,255,0.16);
        background: rgba(79,70,229,0.20);
        color:#fff;
        font-weight:800;
        text-decoration:none;
        cursor:pointer;
        transition: all .15s ease-in-out;
    }
    .docs-btn:hover{
        transform: translateY(-1px);
        background: rgba(79,70,229,0.28);
        border-color: rgba(255,255,255,0.25);
        text-decoration:none;
        color:#fff;
    }

    /* File uploader */
    [data-testid="stFileUploader"]{
        background: rgba(255,255,255,0.04);
        border: 1px dashed rgba(255,255,255,0.18);
        border-radius: 18px;
        padding: 10px;
    }

    /* Tabs */
    button[data-baseweb="tab"]{
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- HELPERS --------------------
def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def file_exists(path: str) -> bool:
    try:
        with open(path, "rb"):
            return True
    except Exception:
        return False

@st.cache_data
def pdf_to_base64(path: str) -> str:
    """Read local PDF and return base64 string for iframe embedding."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

@st.cache_resource
def load_models():
    detector = RTDETR(DETECTOR_PATH)

    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
    ocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed")
    return detector, processor, ocr_model

# -------------------- HEADER --------------------
st.markdown(
    """
    <div class="glass">
        <div style="display:flex; align-items:flex-start; justify-content:space-between; gap:14px;">
            <div>
                <p class="title">🚘 Fusion ALPR</p>
                <p class="subtitle">RT-DETR (Plate Detection) → TrOCR (Transformer OCR) • Modern Vision Stack Dashboard</p>
                <div style="margin-top:12px;">
                    <span class="pill"><span class="dot"></span> Systems Online</span>
                    <span class="pill">⚡ Low-latency Pipeline</span>
                    <span class="pill">🧠 Transformer Inference</span>
                </div>
            </div>
            <div style="margin-top:6px;">
                <a class="docs-btn" href="#docs">📄 Documentation</a>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("### ⚙️ Control Panel")
    st.caption("Tune detection + view runtime metrics in real-time.")

    device = get_device()
    if device == "cuda":
        st.success("GPU: CUDA available ✅")
    else:
        st.warning("GPU: Not detected (CPU mode) ⚠️")

    conf_threshold = st.slider("Detection Confidence", 0.25, 1.0, 0.45, 0.01)
    draw_boxes = st.toggle("Draw bounding boxes", value=True)
    show_crop = st.toggle("Show plate crop preview", value=True)
    auto_upper = st.toggle("Auto-format OCR (uppercase + strip spaces)", value=True)

    st.markdown("---")
    st.markdown("### 🧩 Architecture Health")
    st.success("RT-DETR: Active")
    st.success("TrOCR: Active")

# -------------------- LOAD MODELS WITH SPINNER --------------------
with st.spinner("Booting vision transformers..."):
    detector, ocr_processor, ocr_model = load_models()

# Move OCR model to device for performance
device = get_device()
try:
    ocr_model = ocr_model.to(device)
except Exception:
    pass

# -------------------- MAIN LAYOUT --------------------
tab_live, tab_about = st.tabs(["📥 Inference Console", "🧾 System Info"])

with tab_live:
    left, right = st.columns([1.05, 1])

    with left:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown("#### 1) Input Sensor Data")
        uploaded_file = st.file_uploader(
            "Upload Thermal / Fused / RGB image",
            type=["jpg", "jpeg", "png"],
            help="Best results: clear plate region, minimal blur, decent contrast.",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.write("")
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown("#### 🧪 Tips for Better OCR")
        st.caption(
            "Try higher confidence threshold if you get wrong crops. If text is small, provide a higher-resolution input."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.markdown("#### 2) Transformer Output")
        out_img_placeholder = st.empty()
        st.write("")
        plate_placeholder = st.empty()
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown('<div class="kpi"><p class="kpi-label">Detection Status</p><p class="kpi-value">—</p><p class="kpi-sub">Waiting…</p></div>', unsafe_allow_html=True)
    k2.markdown('<div class="kpi"><p class="kpi-label">Detections</p><p class="kpi-value">0</p><p class="kpi-sub">Boxes found</p></div>', unsafe_allow_html=True)
    k3.markdown('<div class="kpi"><p class="kpi-label">OCR Output</p><p class="kpi-value">—</p><p class="kpi-sub">Plate text</p></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="kpi"><p class="kpi-label">Confidence</p><p class="kpi-value">{conf_threshold:.2f}</p><p class="kpi-sub">Threshold</p></div>', unsafe_allow_html=True)

    # -------------------- INFERENCE --------------------
    if uploaded_file:
        t0 = time.time()

        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)

        # Show input
        with left:
            st.markdown('<div class="glass">', unsafe_allow_html=True)
            st.markdown("#### 📸 Input Preview")
            st.image(image, channels="BGR", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # Detect
        det_start = time.time()
        results = detector(image, conf=conf_threshold)
        det_end = time.time()

        annotated_img = image.copy()
        best_plate_text = ""
        best_conf = -1.0
        best_crop = None
        boxes_count = 0

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                boxes_count += 1

                # confidence
                try:
                    bconf = float(box.conf[0])
                except Exception:
                    bconf = 0.0

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                plate_crop = image[y1:y2, x1:x2]
                if plate_crop.size == 0:
                    continue

                pil_plate = Image.fromarray(cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB))

                # OCR
                pixel_values = ocr_processor(images=pil_plate, return_tensors="pt").pixel_values
                pixel_values = pixel_values.to(device) if hasattr(pixel_values, "to") else pixel_values

                generated_ids = ocr_model.generate(pixel_values)
                text = ocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

                if auto_upper:
                    text = text.replace(" ", "").upper()

                # keep best by detection confidence (simple + effective)
                if bconf > best_conf:
                    best_conf = bconf
                    best_plate_text = text
                    best_crop = plate_crop

                if draw_boxes:
                    cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 3)
                    cv2.putText(
                        annotated_img,
                        f"{bconf:.2f}",
                        (x1, max(0, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

        total_time = time.time() - t0

        # Output image
        out_img_placeholder.image(annotated_img, channels="BGR", caption="Detected region(s)", use_container_width=True)

        # Plate display
        if best_plate_text.strip():
            plate_placeholder.markdown(
                f"""
                <div class="plate">
                    <div style="display:flex; align-items:center; justify-content:space-between; gap:12px;">
                        <div>
                            <div style="opacity:0.85; font-weight:700;">🔍 Decoded License Plate</div>
                            <p class="plate-text">{best_plate_text}</p>
                            <div class="plate-hint">
                                Best Box Confidence: <b>{best_conf:.2f}</b> • Total Latency: <b>{total_time:.2f}s</b>
                            </div>
                        </div>
                        <div style="text-align:right; opacity:0.85;">
                            <div class="pill"><span class="dot"></span> Match Found</div>
                            <div style="margin-top:10px; font-size:12px;">
                                Detection: <b>{(det_end - det_start):.2f}s</b><br/>
                                Device: <b>{device.upper()}</b>
                            </div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            plate_placeholder.markdown(
                f"""
                <div class="plate" style="background: linear-gradient(135deg, rgba(245,158,11,0.18), rgba(255,255,255,0.02));">
                    <div style="display:flex; align-items:center; justify-content:space-between;">
                        <div>
                            <div style="opacity:0.85; font-weight:700;">⚠️ No clear plate decoded</div>
                            <p style="margin:10px 0 0 0; font-size:18px; font-weight:700;">Try adjusting confidence or use a sharper image.</p>
                            <div class="plate-hint">Total Latency: <b>{total_time:.2f}s</b></div>
                        </div>
                        <div class="pill"><span class="dot-warn"></span> Needs Better Input</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Crop preview (optional)
        if show_crop and best_crop is not None:
            with left:
                st.write("")
                st.markdown('<div class="glass">', unsafe_allow_html=True)
                st.markdown("#### 🔎 Best Plate Crop Preview")
                st.image(best_crop, channels="BGR", use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

        # Update KPI cards
        k1.markdown(
            f'<div class="kpi"><p class="kpi-label">Detection Status</p><p class="kpi-value">{"OK" if boxes_count>0 else "—"}</p><p class="kpi-sub">{"Plate candidate found" if boxes_count>0 else "No detections"}</p></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="kpi"><p class="kpi-label">Detections</p><p class="kpi-value">{boxes_count}</p><p class="kpi-sub">Boxes found</p></div>',
            unsafe_allow_html=True,
        )
        k3.markdown(
            f'<div class="kpi"><p class="kpi-label">OCR Output</p><p class="kpi-value">{best_plate_text if best_plate_text else "—"}</p><p class="kpi-sub">Plate text</p></div>',
            unsafe_allow_html=True,
        )
        k4.markdown(
            f'<div class="kpi"><p class="kpi-label">Confidence</p><p class="kpi-value">{conf_threshold:.2f}</p><p class="kpi-sub">Threshold</p></div>',
            unsafe_allow_html=True,
        )

    else:
        out_img_placeholder.info("System ready. Upload an image to begin inference.")
        plate_placeholder.markdown(
            """
            <div class="plate" style="background: linear-gradient(135deg, rgba(99,102,241,0.20), rgba(255,255,255,0.02));">
                <div style="display:flex; align-items:center; justify-content:space-between;">
                    <div>
                        <div style="opacity:0.9; font-weight:800;">🛰️ Awaiting Sensor Frame</div>
                        <p style="margin:10px 0 0 0; font-size:18px; font-weight:700;">Upload a fused/thermal image to decode plate text.</p>
                        <div class="plate-hint">Tip: Use clear, high-res captures.</div>
                    </div>
                    <div class="pill"><span class="dot"></span> Online</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_about:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown("### 🧠 What this app does")
    st.write(
        """
        **Fusion ALPR** runs a 2-stage transformer pipeline:

        1) **RT-DETR** detects license plate regions (fast + accurate detection).
        2) **Transformer OCR** reads the cropped plate text using an encoder-decoder transformer.

        The UI is built like a modern ops dashboard: KPI cards, tabs, device status, and a clean output panel.
        """
    )

    st.markdown("### ✅ Recommended improvements (optional)")
    st.write(
        """
        - Pick the **best box** by *combining* detection confidence + OCR quality score (beam log-prob).
        - Add **image enhancement** on crop (CLAHE / sharpening) before OCR.
        
        """
    )
    
    

    st.markdown("---")
    st.markdown('<div id="docs"></div>', unsafe_allow_html=True)
    st.markdown("### 📄 Project Documentation")

    if file_exists(DOC_PATH):

        # PDF open controls
        with open(DOC_PATH, "rb") as f:
            st.download_button(
            "⬇ Download Documentation",
            data=f.read(),
            file_name="Fusion_ALPR_Documentation.pdf",
            mime="application/pdf",
            use_container_width=True,
        )     

        
    else:
        st.warning(f"Documentation file not found: `{DOC_PATH}`. Keep `documentation.pdf` in the same folder as `vision.py`.")

    st.markdown("</div>", unsafe_allow_html=True)