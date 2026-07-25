import os
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import streamlit as st
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image


# ---------------------------------------------------------
# Streamlit page settings
# ---------------------------------------------------------

st.set_page_config(
    page_title="Crack Detection System",
    page_icon="🔍",
    layout="wide",
)


# ---------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "newhope2.pth7"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

INFER_THRESH = 0.35


# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------

st.markdown(
    """
    <style>
        .main {
            background-color: #f5f7fb;
        }

        .main-title {
            text-align: center;
            font-size: 42px;
            font-weight: 700;
            margin-bottom: 4px;
        }

        .sub-title {
            text-align: center;
            color: #5f6b7a;
            font-size: 18px;
            margin-bottom: 30px;
        }

        .result-box {
            padding: 18px;
            border-radius: 12px;
            background-color: white;
            border: 1px solid #e5e7eb;
            text-align: center;
        }

        .metric-title {
            color: #6b7280;
            font-size: 15px;
        }

        .metric-value {
            color: #111827;
            font-size: 28px;
            font-weight: bold;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Model creation using the same tested logic
# ---------------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}"
        )

    try:
        loaded_model = smp.UnetPlusPlus(
            encoder_name="mit_b2",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
            activation=None,
        ).to(DEVICE)

    except Exception:
        loaded_model = smp.UnetPlusPlus(
            encoder_name="timm-efficientnet-b2",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
            activation=None,
        ).to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
    )

    loaded_model.load_state_dict(state_dict)
    loaded_model.eval()

    return loaded_model


# ---------------------------------------------------------
# Inference transformation
# ---------------------------------------------------------

infer_tf = A.Compose(
    [
        A.Resize(768, 768),
        A.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
        ToTensorV2(),
    ]
)


# ---------------------------------------------------------
# Post-processing
# ---------------------------------------------------------

def postprocess_mask(
    prediction: np.ndarray,
    threshold: float,
) -> np.ndarray:
    mask = cv2.GaussianBlur(
        prediction,
        (5, 5),
        0,
    )

    mask = (mask > threshold).astype(np.uint8) * 255

    kernel = np.ones(
        (3, 3),
        np.uint8,
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1,
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2,
    )

    number_of_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(mask)
    )

    clean_mask = np.zeros_like(mask)

    for label_index in range(1, number_of_labels):
        area = stats[label_index, cv2.CC_STAT_AREA]

        if area > 50:
            clean_mask[labels == label_index] = 255

    return clean_mask


# ---------------------------------------------------------
# TTA prediction
# ---------------------------------------------------------

def predict_tta(
    model,
    image: np.ndarray,
) -> np.ndarray:
    transformed_image = infer_tf(
        image=image
    )["image"].unsqueeze(0).to(DEVICE)

    predictions = []

    with torch.no_grad():
        original_prediction = torch.sigmoid(
            model(transformed_image)
        )

        predictions.append(original_prediction)

        horizontal_image = torch.flip(
            transformed_image,
            dims=[3],
        )

        horizontal_prediction = torch.sigmoid(
            model(horizontal_image)
        )

        horizontal_prediction = torch.flip(
            horizontal_prediction,
            dims=[3],
        )

        predictions.append(horizontal_prediction)

        vertical_image = torch.flip(
            transformed_image,
            dims=[2],
        )

        vertical_prediction = torch.sigmoid(
            model(vertical_image)
        )

        vertical_prediction = torch.flip(
            vertical_prediction,
            dims=[2],
        )

        predictions.append(vertical_prediction)

    average_prediction = torch.mean(
        torch.stack(predictions),
        dim=0,
    )

    average_prediction = (
        average_prediction
        .squeeze()
        .cpu()
        .numpy()
    )

    original_height, original_width = image.shape[:2]

    average_prediction = cv2.resize(
        average_prediction,
        (original_width, original_height),
    )

    return average_prediction


# ---------------------------------------------------------
# Overlay creation
# ---------------------------------------------------------

def create_overlay(
    image_rgb: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    overlay = image_rgb.copy()

    red_layer = np.zeros_like(overlay)
    red_layer[:, :, 0] = mask

    overlay = cv2.addWeighted(
        overlay,
        0.7,
        red_layer,
        0.3,
        0,
    )

    return overlay


# ---------------------------------------------------------
# Severity calculation
# ---------------------------------------------------------

def calculate_severity(mask: np.ndarray):
    crack_pixels = np.count_nonzero(mask)
    total_pixels = mask.size

    crack_percentage = (
        crack_pixels / total_pixels
    ) * 100

    if crack_percentage < 0.5:
        severity = "No significant crack"
    elif crack_percentage < 3:
        severity = "Low"
    elif crack_percentage < 10:
        severity = "Moderate"
    else:
        severity = "High"

    return round(crack_percentage, 2), severity


# ---------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------

st.markdown(
    '<div class="main-title">Crack Detection System</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="sub-title">
        Upload a surface image to detect and highlight cracks.
    </div>
    """,
    unsafe_allow_html=True,
)


try:
    with st.spinner("Loading trained model..."):
        model = load_model()

    st.caption(
    f"Model ready • Running on {DEVICE.upper()}"
)

except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()


st.markdown("### Upload image")

uploaded_file = st.file_uploader(
    "Choose a surface image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Supported formats: JPG, JPEG, PNG and WebP",
    label_visibility="collapsed",
)


threshold = INFER_THRESH

st.caption(
    "The model uses a fixed detection threshold of 0.35 "
    "for consistent results."
)


if uploaded_file is not None:
    uploaded_image = Image.open(
        uploaded_file
    ).convert("RGB")

    image_rgb = np.array(uploaded_image)

    st.subheader("Selected image")

    st.image(
        image_rgb,
        caption=uploaded_file.name,
        use_container_width=True,
    )

    detect_button = st.button(
        "Detect Cracks",
        type="primary",
        use_container_width=True,
    )

    if detect_button:
        with st.spinner(
            "Analyzing the image. Please wait..."
        ):
            probability_map = predict_tta(
                model,
                image_rgb,
            )

            mask = postprocess_mask(
                probability_map,
                threshold,
            )

            overlay = create_overlay(
                image_rgb,
                mask,
            )

            crack_percentage, severity = (
                calculate_severity(mask)
            )

        st.success("Detection completed successfully.")

        metric_col1, metric_col2, metric_col3 = (
            st.columns(3)
        )

        with metric_col1:
            st.metric(
                "Crack percentage",
                f"{crack_percentage}%",
            )

        with metric_col2:
            st.metric(
                "Severity",
                severity,
            )

        with metric_col3:
            st.metric(
                "Threshold",
                threshold,
            )

        st.subheader("Detection results")

        original_col, mask_col, overlay_col = (
            st.columns(3)
        )

        with original_col:
            st.markdown("### Original image")
            st.image(
                image_rgb,
                use_container_width=True,
            )

        with mask_col:
            st.markdown("### Crack mask")
            st.image(
                mask,
                clamp=True,
                use_container_width=True,
            )

        with overlay_col:
            st.markdown("### Detection overlay")
            st.image(
                overlay,
                use_container_width=True,
            )

        mask_success, mask_buffer = cv2.imencode(
            ".png",
            mask,
        )

        overlay_bgr = cv2.cvtColor(
            overlay,
            cv2.COLOR_RGB2BGR,
        )

        overlay_success, overlay_buffer = cv2.imencode(
            ".png",
            overlay_bgr,
        )

        if mask_success and overlay_success:
            download_col1, download_col2 = st.columns(2)

            with download_col1:
                st.download_button(
                    label="Download crack mask",
                    data=mask_buffer.tobytes(),
                    file_name="crack_mask.png",
                    mime="image/png",
                    use_container_width=True,
                )

            with download_col2:
                st.download_button(
                    label="Download overlay",
                    data=overlay_buffer.tobytes(),
                    file_name="crack_overlay.png",
                    mime="image/png",
                    use_container_width=True,
                )

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#6b7280; font-size:14px;">
        Crack Detection System • Deep Learning Based Segmentation
    </div>
    """,
    unsafe_allow_html=True,
)