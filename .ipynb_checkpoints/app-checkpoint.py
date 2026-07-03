import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile

# Load trained model
model = YOLO("runs/detect/train-2/weights/best.pt")

st.set_page_config(page_title="AI Defect Detection")

st.title("🔍 AI-Based Defect Detection System")
st.write("Upload a material image to detect defects.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:

        image.save(tmp.name)

        results = model.predict(
            source=tmp.name,
            conf=0.25
        )

        result_img = results[0].plot()

        st.image(
     result_img,
     caption="Detection Result"
     )

        st.success("Detection Completed!")