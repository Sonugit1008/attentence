
import streamlit as st
import cv2
import os
import re
import pickle
import threading
import numpy as np
import pandas as pd

from datetime import datetime
from zoneinfo import ZoneInfo
from sklearn.linear_model import LogisticRegression
from streamlit_option_menu import option_menu
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

# ---------------- CONFIG ----------------

st.set_page_config(
    page_title="Attendance System",
    page_icon="📋",
    layout="wide"
)

MODEL_PATH = "model.pkl"
IMAGE_DIR = "images"
ATTENDANCE_FILE = "attendance.xlsx"
MAX_IMAGES = 500

CASCADE_PATH = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

CASCADE = cv2.CascadeClassifier(CASCADE_PATH)

if CASCADE.empty():
    st.error("Face detection model load nahi hua!")
    st.stop()

# ---------------- CSS ----------------

st.markdown("""
<style>
section[data-testid="stSidebar"] {
    background-color: #f0f2f6;
}
.main-title {
    background-color: #2c3e50;
    padding: 15px;
    border-radius: 10px;
    text-align: center;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ---------------- SESSION ----------------

if "login" not in st.session_state:
    st.session_state.login = False


# ---------------- FACE PROCESSOR ----------------

class FaceProcessor(VideoProcessorBase):

    def __init__(self, mode="capture", name=None, model=None):

        self.mode = mode
        self.name = name
        self.model = model

        self.count = 0
        self.last_pred = None
        self.error = None

        self.lock = threading.Lock()

        self.cascade = cv2.CascadeClassifier(CASCADE_PATH)

        if self.mode == "capture" and self.name:
            os.makedirs(
                os.path.join(IMAGE_DIR, self.name),
                exist_ok=True
            )

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(30, 30)
        )

        for x, y, w, h in faces:

            face = gray[y:y+h, x:x+w]

            if self.mode == "capture":

                if self.count < MAX_IMAGES:

                    resized = cv2.resize(face, (100, 100))

                    filename = os.path.join(
                        IMAGE_DIR,
                        self.name,
                        f"{self.count}.jpg"
                    )

                    with self.lock:

                        if self.count < MAX_IMAGES:

                            saved = cv2.imwrite(
                                filename,
                                resized
                            )

                            if saved:
                                self.count += 1
                            else:
                                self.error = "Image save nahi hui"

                label = f"Captured: {self.count}/{MAX_IMAGES}"

                color = (0, 255, 0)

            elif self.mode == "predict" and self.model is not None:

                resized = cv2.resize(face, (100, 100))

                processed = resized.flatten().astype(np.float64)

                prediction = self.model.predict(
                    [processed]
                )[0]

                with self.lock:
                    self.last_pred = prediction

                label = str(prediction)
                color = (0, 255, 0)

            else:
                label = "Face Detected"
                color = (255, 0, 0)

            cv2.rectangle(
                img,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            cv2.putText(
                img,
                label,
                (x, max(y-10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        return type(frame).from_ndarray(
            img,
            format="bgr24"
        )


# ---------------- LOGIN ----------------

def login():

    st.title("🔐 Admin Login")

    with st.form("login_form"):

        user = st.text_input("Username")

        pwd = st.text_input(
            "Password",
            type="password"
        )

        submit = st.form_submit_button("Login")

    if submit:

        if user == "admin" and pwd == "admin":

            st.session_state.login = True
            st.rerun()

        else:
            st.error("Invalid username or password")


# ---------------- ATTENDANCE ----------------

def mark_attendance(name):

    now = datetime.now(ZoneInfo("Asia/Kolkata"))

    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    if os.path.exists(ATTENDANCE_FILE):

        df = pd.read_excel(ATTENDANCE_FILE)

    else:

        df = pd.DataFrame(
            columns=["Name", "Date", "Time"]
        )

    if not df.empty:

        duplicate = (
            (df["Name"].astype(str) == name)
            &
            (pd.to_datetime(
                df["Date"],
                errors="coerce"
            ).dt.strftime("%Y-%m-%d") == date)
        ).any()

        if duplicate:
            st.warning(f"{name} ki attendance aaj already marked hai.")
            return False

    new_row = pd.DataFrame(
        [[name, date, time]],
        columns=["Name", "Date", "Time"]
    )

    df = pd.concat(
        [df, new_row],
        ignore_index=True
    )

    df.to_excel(
        ATTENDANCE_FILE,
        index=False
    )

    st.success(f"✅ Attendance marked for {name}")

    return True


# ---------------- TRAIN MODEL ----------------

def train_model():

    X = []
    Y = []

    if not os.path.exists(IMAGE_DIR):

        st.error("Dataset folder nahi mila!")
        return

    for person in os.listdir(IMAGE_DIR):

        person_path = os.path.join(
            IMAGE_DIR,
            person
        )

        if not os.path.isdir(person_path):
            continue

        for img_name in os.listdir(person_path):

            path = os.path.join(
                person_path,
                img_name
            )

            image = cv2.imread(
                path,
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                continue

            image = cv2.resize(
                image,
                (100, 100)
            )

            image = image.flatten().astype(
                np.float64
            )

            X.append(image)
            Y.append(person)

    if len(X) == 0:

        st.error("Training ke liye valid images nahi mili!")
        return

    if len(set(Y)) < 2:

        st.error(
            "Training ke liye kam se kam 2 students ki images chahiye!"
        )
        return

    try:

        with st.spinner("Model training ho raha hai..."):

            model = LogisticRegression(
                max_iter=1000
            )

            model.fit(X, Y)

            with open(MODEL_PATH, "wb") as f:
                pickle.dump(model, f)

        st.success("✅ Model trained successfully!")

        st.write("Total Images:", len(X))
        st.write("Total Students:", len(set(Y)))

    except Exception as e:

        st.error(f"Training error: {e}")


# ---------------- LOAD MODEL ----------------

def load_model():

    if os.path.exists(MODEL_PATH):

        try:

            with open(MODEL_PATH, "rb") as f:
                return pickle.load(f)

        except Exception as e:

            st.error(f"Model loading error: {e}")

    return None


# ---------------- MAIN APP ----------------

if not st.session_state.login:

    login()

else:

    # -------- HEADER --------

    st.markdown("""
    <div class="main-title">
        <h1>📋 Face Recognition Attendance System</h1>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    # -------- SIDEBAR --------

    with st.sidebar:

        st.title("📌 Navigation")

        selected = option_menu(
            menu_title=None,
            options=[
                "Capture Face",
                "Train Model",
                "Webcam"
            ],
            icons=[
                "camera",
                "cpu",
                "camera-video"
            ],
            default_index=0
        )

        st.divider()

        if os.path.exists(ATTENDANCE_FILE):

            with open(ATTENDANCE_FILE, "rb") as f:

                st.download_button(
                    label="📥 Download Attendance",
                    data=f.read(),
                    file_name="attendance.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

        st.write("")

        if st.button("🚪 Logout"):

            st.session_state.login = False
            st.rerun()

    # ====================================
    # CAPTURE FACE
    # ====================================

    if selected == "Capture Face":

        st.header("📸 Capture Student Faces")

        st.info(
            "Student ka naam enter karein aur browser webcam start karein."
        )

        name = st.text_input(
            "Enter Student Name"
        )

        safe_name = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            name.strip()
        )

        if name.strip() and safe_name:

            st.write(f"Student: **{safe_name}**")

            ctx = webrtc_streamer(
                key="capture-webcam",
                video_processor_factory=lambda: FaceProcessor(
                    mode="capture",
                    name=safe_name
                ),
                media_stream_constraints={
                    "video": True,
                    "audio": False
                },
                async_processing=True
            )

            if ctx.video_processor:

                processor = ctx.video_processor

                st.metric(
                    "Captured Images",
                    f"{processor.count} / {MAX_IMAGES}"
                )

                if processor.error:
                    st.error(processor.error)

                if processor.count >= MAX_IMAGES:
                    st.success("✅ 500 images captured!")

        else:

            st.warning("Please enter a valid student name.")

    # ====================================
    # TRAIN MODEL
    # ====================================

    elif selected == "Train Model":

        st.header("🧠 Train Face Recognition Model")

        st.write(
            "Model training ke liye kam se kam 2 students ka dataset capture karein."
        )

        if st.button(
            "🚀 Train Model",
            use_container_width=True
        ):

            train_model()

    # ====================================
    # WEBCAM RECOGNITION
    # ====================================

    elif selected == "Webcam":

        st.header("🎥 Live Face Recognition")

        model = load_model()

        if model is None:

            st.warning(
                "Pehle Train Model section mein model train karein."
            )

        else:

            st.info(
                "Start button dabayein aur browser ko camera permission dein."
            )

            ctx = webrtc_streamer(
                key="recognition-webcam",
                video_processor_factory=lambda: FaceProcessor(
                    mode="predict",
                    model=model
                ),
                media_stream_constraints={
                    "video": True,
                    "audio": False
                },
                async_processing=True
            )

            st.divider()

            st.subheader("👤 Detected Student")

            if st.button("🔄 Check Detected Face"):

                if ctx.video_processor:

                    with ctx.video_processor.lock:

                        detected = ctx.video_processor.last_pred

                    if detected:

                        st.success(
                            f"Face Recognized: {detected}"
                        )

                        st.session_state.last_pred = detected

                    else:

                        st.warning(
                            "Abhi tak koi face recognize nahi hua."
                        )

                else:

                    st.warning("Pehle webcam start karein.")

            if st.button(
                "✅ Mark Attendance",
                use_container_width=True
            ):

                detected = st.session_state.get(
                    "last_pred"
                )

                if detected:

                    mark_attendance(detected)

                else:

                    st.warning(
                        "Pehle face detect aur recognize karein."
                    )

            if st.button("Clear Detected Student"):

                st.session_state.last_pred = None
                st.rerun()

