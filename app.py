
import streamlit as st
import numpy as np
import mediapipe as mp
import io
import os
import urllib.request

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from PIL import Image, ImageDraw, ImageOps
from tensorflow.keras.models import load_model


# SAYFA AYARLARI
st.set_page_config(
    page_title="FaceLand AI",
    page_icon="😊",
    layout="wide"
)


# MODELİ YÜKLE
@st.cache_resource
def load_face_model():
    return load_model("FaceLand_model.keras", compile=False)


model = load_face_model()


# MEDIAPIPE YÜZ TESPİT MODELİ
@st.cache_resource
def load_face_detector():

    model_path = "blaze_face_short_range.tflite"

    if not os.path.exists(model_path):
        url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "face_detector/blaze_face_short_range/float16/1/"
            "blaze_face_short_range.tflite"
        )

        urllib.request.urlretrieve(url, model_path)

    base_options = python.BaseOptions(
        model_asset_path=model_path
    )

    options = vision.FaceDetectorOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=0.5
    )

    return vision.FaceDetector.create_from_options(options)


face_detector = load_face_detector()


# YÜZ NOKTALARI
keypoint_names = [
    "Left Eye Center",
    "Right Eye Center",
    "Left Eye Inner Corner",
    "Left Eye Outer Corner",
    "Right Eye Inner Corner",
    "Right Eye Outer Corner",
    "Left Eyebrow Inner End",
    "Left Eyebrow Outer End",
    "Right Eyebrow Inner End",
    "Right Eyebrow Outer End",
    "Nose Tip",
    "Mouth Left Corner",
    "Mouth Right Corner",
    "Mouth Center Top Lip",
    "Mouth Center Bottom Lip"
]


# GÖRÜNTÜYÜ HAZIRLA
def prepare_image(image):

    image = ImageOps.exif_transpose(image).convert("RGB")

    image_array = np.array(image)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=image_array
    )

    results = face_detector.detect(mp_image)

    if not results.detections:
        return None, None

    box = results.detections[0].bounding_box

    width, height = image.size

    x1 = box.origin_x
    y1 = box.origin_y
    x2 = x1 + box.width
    y2 = y1 + box.height

    face_width = x2 - x1
    face_height = y2 - y1

    # Yüz çevresine biraz boşluk ekle
    x1 = max(0, x1 - int(face_width * 0.20))
    x2 = min(width, x2 + int(face_width * 0.20))

    y1 = max(0, y1 - int(face_height * 0.20))
    y2 = min(height, y2 + int(face_height * 0.20))

    face = image.crop((x1, y1, x2, y2))

    # Kare görüntü oluştur
    side = max(face.size)

    square = Image.new(
        "RGB",
        (side, side),
        "white"
    )

    square.paste(
        face,
        (
            (side - face.width) // 2,
            (side - face.height) // 2
        )
    )

    # 96x96 boyutuna getir
    face = square.resize((96, 96))

    gray = face.convert("L")

    input_data = (
        np.array(gray)
        .astype("float32") / 255.0
    )

    input_data = input_data.reshape(1, 96, 96, 1)

    return face, input_data


# YÜZ NOKTALARINI ÇİZ
def draw_landmarks(image, predictions):

    result = image.convert("RGB")

    draw = ImageDraw.Draw(result)

    points = predictions.reshape(15, 2)

    for x, y in points:

        x = int(np.clip(x, 0, 95))
        y = int(np.clip(y, 0, 95))

        draw.ellipse(
            (x - 3, y - 3, x + 3, y + 3),
            fill="red",
            outline="white",
            width=1
        )

    return result


# ARAYÜZ
st.title("😊 FaceLand AI")

st.subheader("Facial Keypoints Detection")

st.write(
    "Upload a face image to detect 15 important facial landmarks."
)

uploaded_file = st.file_uploader(
    "Upload a face image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file)

    with st.spinner("Detecting face..."):

        face_image, input_data = prepare_image(image)

    if face_image is None:

        st.error(
            "No face detected. Please upload another image."
        )

    else:

        # TAHMİN
        predictions = model.predict(
            input_data,
            verbose=0
        )[0]

        # NOKTALARI ÇİZ
        result_image = draw_landmarks(
            face_image,
            predictions
        )

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Processed Face")

            st.image(
                face_image,
                use_container_width=True
            )

        with col2:

            st.subheader("Predicted Landmarks")

            st.image(
                result_image,
                use_container_width=True
            )

        # KOORDİNATLAR
        st.subheader("Predicted Coordinates")

        points = predictions.reshape(15, 2)

        for name, (x, y) in zip(keypoint_names, points):

            st.write(
                f"**{name}:** X = {x:.2f}, Y = {y:.2f}"
            )

        # SONUCU İNDİR
        buffer = io.BytesIO()

        result_image.save(
            buffer,
            format="PNG"
        )

        st.download_button(
            "Download Result",
            data=buffer.getvalue(),
            file_name="FaceLand_result.png",
            mime="image/png"
        )

else:

    st.info("Please upload a face image to start.")
