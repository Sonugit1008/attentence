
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


# ==================================================
# CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Face Attendance System",
    page_icon="📋",
    layout="wide"
)

MODEL_PATH = "model.pkl"
IMAGE_DIR = "images"
ATTENDANCE_FILE = "attendance.xlsx"
CASCADE_FILE = "haarcascade_frontalface_default.xml"

MAX_IMAGES = 500


# ==================================================
# OPENCV CHECK
# ==================================================

if not hasattr(cv2, "CascadeClassifier"):

    st.error("OpenCV installation error!")

    st.code(
        f"OpenCV version: {getattr(cv2, '__version__', 'Unknown')}\n"
        f"OpenCV file: {getattr(cv2, '__file__', 'Unknown')}"
    )

    st.error(
        "CascadeClassifier available nahi hai. "
        "requirements.txt mein OpenCV installation check karein."
    )

    st.stop()


# ==================================================
# LOAD HAAR CASCADE
# ==================================================

if not os.path.exists(CASCADE_FILE):

    st.error(
        "Haarcascade XML file nahi mili. "
        "XML file ko app.py ke same folder mein upload karein."
    )

    st.stop()


try:

    CASCADE = cv2.CascadeClassifier(CASCADE_FILE)

    if CASCADE.empty():

        st.error("Haarcascade XML file load nahi hui!")
        st.stop()

except Exception as e:

    st.error(f"OpenCV Cascade Error: {e}")
    st.stop()


# ==================================================
# CSS
# ==================================================

st.markdown("""
<style>

.main-title {
    background: #2c3e50;
    color: white;
    padding: 18px;
    text-align: center;
    border-radius: 12px;
}

section[data-testid="stSidebar"] {
    background-color: #f0f2f6;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# SESSION STATE
# ==================================================

if "login" not in st.session_state:
    st.session_state.login = False

if "last_pred" not in st.session_state:
    st.session_state.last_pred = None


# ==================================================
# LOGIN
# ==================================================

def login():

    st.title("🔐 Admin Login")

    with st.form("login_form"):

        username = st.text_input("Username")

        password = st.text_input(
            "Password",
            type="password"
        )

        submit = st.form_submit_button("Login")

    if submit:

        if username == "admin" and password == "admin":

            st.session_state.login = True
            st.rerun()

        else:

            st.error("Invalid Username or Password")


# ==================================================
# FACE PROCESSOR
# ==================================================

class FaceProcessor(VideoProcessorBase):

    def __init__(self, mode="capture", name=None, model=None):

        self.mode = mode
        self.name = name
        self.model = model

        self.count = 0
        self.last_pred = None
        self.error = None

        self.lock = threading.Lock()

        self.cascade = cv2.CascadeClassifier(
            CASCADE_FILE
        )

        if self.mode == "capture" and self.name:

            self.folder = os.path.join(
                IMAGE_DIR,
                self.name
            )

            os.makedirs(
                self.folder,
                exist_ok=True
            )

            existing = [
                f for f in os.listdir(self.folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            self.count = len(existing)

    def recv(self, frame):

        img = frame.to_ndarray(
            format="bgr24"
        )

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(40, 40)
        )

        for x, y, w, h in faces:

            face = gray[y:y+h, x:x+w]

            label = "Face Detected"
            color = (255, 0, 0)

            # -------- CAPTURE MODE --------

            if self.mode == "capture":

                if self.count < MAX_IMAGES:

                    resized = cv2.resize(
                        face,
                        (100, 100)
                    )

                    with self.lock:

                        if self.count < MAX_IMAGES:

                            filename = os.path.join(
                                self.folder,
                                f"{self.count}.jpg"
                            )

                            success = cv2.imwrite(
                                filename,
                                resized
                            )

                            if success:

                                self.count += 1

                            else:

                                self.error = "Image save failed"

                label = f"Captured {self.count}/{MAX_IMAGES}"
                color = (0, 255, 0)

            # -------- PREDICTION MODE --------

            elif self.mode == "predict" and self.model is not None:

                resized = cv2.resize(
                    face,
                    (100, 100)
                )

                processed = resized.flatten().astype(
                    np.float64
                )

                try:

                    prediction = self.model.predict(
                        [processed]
                    )[0]

                    with self.lock:
                        self.last_pred = str(prediction)

                    label = str(prediction)
                    color = (0, 255, 0)

                except Exception as e:

                    self.error = str(e)
                    label = "Prediction Error"
                    color = (0, 0, 255)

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
                0.65,
                color,
                2
            )

        return type(frame).from_ndarray(
            img,
            format="bgr24"
        )


# ==================================================
# MARK ATTENDANCE
# ==================================================

def mark_attendance(name):

    now = datetime.now(
        ZoneInfo("Asia/Kolkata")
    )

    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    if os.path.exists(ATTENDANCE_FILE):

        df = pd.read_excel(
            ATTENDANCE_FILE
        )

    else:

        df = pd.DataFrame(
            columns=["Name", "Date", "Time"]
        )

    if not df.empty:

        existing_dates = pd.to_datetime(
            df["Date"],
            errors="coerce"
        ).dt.strftime("%Y-%m-%d")

        duplicate = (
            (df["Name"].astype(str) == name)
            &
            (existing_dates == date)
        ).any()

        if duplicate:

            st.warning(
                f"{name} ki attendance aaj already marked hai."
            )

            return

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

    st.success(
        f"✅ Attendance marked for {name}"
    )


# ==================================================
# TRAIN MODEL
# ==================================================

def train_model():

    X = []
    Y = []

    if not os.path.exists(IMAGE_DIR):

        st.error("Images dataset folder nahi mila!")
        return

    for person in os.listdir(IMAGE_DIR):

        person_path = os.path.join(
            IMAGE_DIR,
            person
        )

        if not os.path.isdir(person_path):
            continue

        for filename in os.listdir(person_path):

            if not filename.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                continue

            path = os.path.join(
                person_path,
                filename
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

            X.append(
                image.flatten().astype(np.float64)
            )

            Y.append(person)

    if len(X) == 0:

        st.error("Valid training images nahi mili!")
        return

    if len(set(Y)) < 2:

        st.error(
            "Kam se kam 2 students ka dataset zaroori hai!"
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

        st.error(f"Training Error: {e}")


# ==================================================
# LOAD MODEL
# ==================================================

def load_model():

    if not os.path.exists(MODEL_PATH):
        return None

    try:

        with open(MODEL_PATH, "rb") as f:

            return pickle.load(f)

    except Exception as e:

        st.error(f"Model loading error: {e}")
        return None


# ==================================================
# MAIN APPLICATION
# ==================================================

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

        st.title("📌 Dashboard")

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
                    "📥 Download Attendance",
                    data=f.read(),
                    file_name="attendance.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

        st.divider()

        if st.button("🚪 Logout"):

            st.session_state.login = False
            st.session_state.last_pred = None

            st.rerun()

    # ==================================================
    # CAPTURE FACE PAGE
    # ==================================================

    if selected == "Capture Face":

        st.header("📸 Capture Student Faces")

        st.info(
            "Student ka naam enter karein. "
            "Webcam start karke face capture karein."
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

            st.write(
                f"Student: **{safe_name}**"
            )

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
                    f"{processor.count}/{MAX_IMAGES}"
                )

                if processor.count >= MAX_IMAGES:

                    st.success(
                        "✅ 500 images captured successfully!"
                    )

                if processor.error:

                    st.error(processor.error)

        else:

            st.warning(
                "Please enter student name."
            )

    # ==================================================
    # TRAIN MODEL PAGE
    # ==================================================

    elif selected == "Train Model":

        st.header("🧠 Train Face Recognition Model")

        st.info(
            "Training ke liye kam se kam 2 students ka dataset capture karein."
        )

        if st.button(
            "🚀 Train Model",
            use_container_width=True
        ):

            train_model()

    # ==================================================
    # WEBCAM PAGE
    # ==================================================

    elif selected == "Webcam":

        st.header("🎥 Live Face Recognition")

        model = load_model()

        if model is None:

            st.warning(
                "Pehle Train Model page par model train karein."
            )

        else:

            st.info(
                "Webcam start karein aur browser camera permission Allow karein."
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

            st.subheader("👤 Recognized Student")

            if st.button("🔄 Check Detected Face"):

                if ctx.video_processor:

                    with ctx.video_processor.lock:

                        detected = (
                            ctx.video_processor.last_pred
                        )

                    if detected:

                        st.session_state.last_pred = detected

                        st.success(
                            f"Recognized: {detected}"
                        )

                    else:

                        st.warning(
                            "Abhi koi face recognize nahi hua."
                        )

                else:

                    st.warning(
                        "Pehle webcam start karein."
                    )

            current = st.session_state.last_pred

            if current:

                st.write(
                    f"Selected Student: **{current}**"
                )

            if st.button(
                "✅ Mark Attendance",
                use_container_width=True
            ):

                if current:

                    mark_attendance(current)

                else:

                    st.warning(
                        "Pehle student ko recognize karein."
                    )

            if st.button("Clear Detected Student"):

                st.session_state.last_pred = None
                st.rerun()
