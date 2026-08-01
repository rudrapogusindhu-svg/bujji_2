import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os


# Page settings
st.set_page_config(
    page_title="Road Damage Detection",
    page_icon="🚧",
    layout="wide"
)


# Sidebar Buttons

st.sidebar.title("🚧 Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Title",
        "Abstract",
        "Upload Dataset",
        "Preprocessing",
        "Training",
        "EDA",
        "Predicting"
    ]
)


# ---------------- TITLE ----------------

if page == "Title":

    st.title("🚧 Real-Time Road Damage Detection Using YOLOv11")

    st.write("""
    This project detects road damages like potholes and cracks
    using YOLOv11 deep learning algorithm.
    """)



# ---------------- ABSTRACT ----------------

elif page == "Abstract":

    st.title("📄 Abstract")

    st.write("""
    Road damage detection is important for road safety and maintenance.
    
    This system uses YOLOv11 object detection model to identify
    different types of road damages from images.
    """)



# ---------------- UPLOAD DATASET ----------------

elif page == "Upload Dataset":

    st.title("📂 Upload Dataset")

    st.write(
        "Dataset is used for YOLOv11 training."
    )

    if os.path.exists("dataset"):

        st.success("Dataset already available ✅")

    else:

        st.warning("Dataset folder not found")



# ---------------- PREPROCESSING ----------------

elif page == "Preprocessing":

    st.title("🔄 Preprocessing")

    st.write("""
    Preprocessing steps:
    
    - Image resizing
    - Image normalization
    - Data checking
    """)



# ---------------- TRAINING ----------------

elif page == "Training":

    st.title("🚀 Training")

    st.write("""
    YOLOv11 model training details:
    
    Model: YOLOv11 Nano
    
    Image Size: 640
    
    Epochs: 50
    """)



# ---------------- EDA ----------------

elif page == "EDA":

    st.title("📊 Exploratory Data Analysis")

    st.write("""
    Dataset analysis:
    
    - Number of images
    - Class distribution
    - Damage categories
    """)



# ---------------- PREDICTING ----------------

elif page == "Predicting":

    st.title("🚧 Road Damage Prediction")


    MODEL_PATH = r"runs\detect\runs\detect\train\weights\best.pt"


    if os.path.exists(MODEL_PATH):

        model = YOLO(MODEL_PATH)


        uploaded = st.file_uploader(
            "Upload Road Image",
            type=["jpg","png","jpeg"]
        )


        if uploaded:

            image = Image.open(uploaded)

            st.image(
                image,
                caption="Input Image"
            )


            results = model(image)


            output = results[0].plot()


            st.image(
                output,
                caption="Detected Result"
            )

    else:

        st.error("Model not found")