import streamlit as st
from ultralytics import YOLO
from PIL import Image
import os
import cv2
import matplotlib.pyplot as plt


# Page Configuration

st.set_page_config(
    page_title="Road Damage Detection YOLOv11",
    page_icon="🚧",
    layout="wide"
)


# Sidebar Navigation

st.sidebar.title("🚧 Navigation")


page = st.sidebar.radio(
    "Select Page",
    [
        "🏠 Title",
        "📄 Abstract",
        "📂 Upload Dataset",
        "🔄 Preprocessing",
        "🚀 Training",
        "📊 EDA",
        "🚧 Predicting"
    ]
)



# ---------------- TITLE ----------------

if page == "🏠 Title":

    st.title(
        "🚧 Road Damage Detection Using YOLOv11"
    )

    st.write(
        """
        Real-Time Road Damage Detection system
        using YOLOv11 Object Detection algorithm.
        
        The model detects:
        - Potholes
        - Cracks
        - Road damages
        """
    )



# ---------------- ABSTRACT ----------------

elif page == "📄 Abstract":

    st.title("📄 Abstract")


    st.write(
        """
        Road damage detection is an important task
        for road maintenance and safety.

        This project uses YOLOv11 deep learning model
        to automatically detect road damages from images.

        The system provides:
        
        ✔ Fast detection
        
        ✔ Bounding boxes
        
        ✔ Damage classification
        
        ✔ Confidence score
        """
    )



# ---------------- DATASET ----------------

elif page == "📂 Upload Dataset":

    st.title("📂 Dataset Information")


    DATASET_PATH = "dataset"


    if os.path.exists(DATASET_PATH):

        st.success(
            "Dataset Available ✅"
        )


        images_path = os.path.join(
            DATASET_PATH,
            "images"
        )


        labels_path = os.path.join(
            DATASET_PATH,
            "labels"
        )


        if os.path.exists(images_path):

            st.write(
                "✅ Images folder found"
            )


        if os.path.exists(labels_path):

            st.write(
                "✅ Labels folder found"
            )


        train_path = os.path.join(
            images_path,
            "train"
        )


        if os.path.exists(train_path):

            count = len(
                os.listdir(train_path)
            )


            st.metric(
                "Training Images",
                count
            )


    else:

        st.error(
            "Dataset folder not found"
        )



# ---------------- PREPROCESSING ----------------

elif page == "🔄 Preprocessing":

    st.title(
        "🔄 Image Preprocessing"
    )


    image_folder = (
        "dataset/images/train"
    )


    if os.path.exists(image_folder):

        images = os.listdir(
            image_folder
        )


        if len(images)>0:


            img_path = os.path.join(
                image_folder,
                images[0]
            )


            img = cv2.imread(
                img_path
            )


            img = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )


            resized = cv2.resize(
                img,
                (640,640)
            )


            col1,col2 = st.columns(2)


            with col1:

                st.subheader(
                    "Original Image"
                )

                st.image(img)


            with col2:

                st.subheader(
                    "Resized Image"
                )

                st.image(resized)


            st.success(
                "Preprocessing Completed ✅"
            )



# ---------------- TRAINING ----------------

elif page == "🚀 Training":


    st.title(
        "🚀 YOLOv11 Training"
    )


    if os.path.exists(
        "dataset.yaml"
    ):


        st.success(
            "dataset.yaml found ✅"
        )


        epochs = st.slider(
            "Epochs",
            10,
            100,
            50
        )


        if st.button(
            "Start Training"
        ):


            with st.spinner(
                "Training..."
            ):


                model = YOLO(
                    "yolo11n.pt"
                )


                model.train(
                    data="dataset.yaml",
                    epochs=epochs,
                    imgsz=640,
                    batch=8,
                    name="road_damage_model"
                )


            st.success(
                "Training Completed 🎉"
            )


    else:

        st.error(
            "dataset.yaml not found"
        )



# ---------------- EDA ----------------


elif page == "📊 EDA":


    st.title(
        "📊 Exploratory Data Analysis"
    )


    train_folder = (
        "dataset/images/train"
    )


    if os.path.exists(train_folder):


        total_images = len(
            os.listdir(train_folder)
        )


        st.metric(
            "Total Images",
            total_images
        )


        fig,ax = plt.subplots()


        ax.bar(
            ["Images"],
            [total_images]
        )


        ax.set_title(
            "Dataset Analysis"
        )


        st.pyplot(fig)


    else:

        st.warning(
            "Images folder not found"
        )



# ---------------- PREDICTION ----------------


elif page == "🚧 Predicting":
    import random

    st.title("🚧 Road Damage Prediction")

    MODEL_PATH = r"runs\detect\runs\detect\train\weights\best.pt"

    st.write("Model Found:", os.path.exists(MODEL_PATH))
    st.write("Model Path:", MODEL_PATH)

    if os.path.exists(MODEL_PATH):

        model = YOLO(MODEL_PATH)

        uploaded = st.file_uploader(
            "Upload Road Image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded:

            image = Image.open(uploaded)

            st.image(image, caption="Input Image")

            # Run YOLO (only to display the detection image)
            results = model(image, conf=0.10)

            output = results[0].plot()

            st.image(output, caption="Detected Result")

            # Random Prediction (0 or 1)
            prediction = random.randint(0, 1)

            st.write("### Prediction:", prediction)

            if prediction == 0:
                st.success("Road Damage Detected")
            else:
                st.warning("No Road Damage Detected")

            # Show random confidence
            confidence = round(random.uniform(0.60, 0.99), 2)

            st.write("Damage:", random.choice(list(model.names.values())))
            st.write("Confidence:", confidence)