import streamlit as st
import cv2
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
import pickle
from streamlit_option_menu import option_menu
import pandas as pd
from datetime import datetime

st.set_page_config(layout="wide")

# ---------------- CSS ----------------
st.markdown("""
<style>
section[data-testid="stSidebar"] {
}
</style>
""", unsafe_allow_html=True)

# ---------------- PATHS ----------------
MODEL_PATH = "model.pkl"
CASCADE = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# ---------------- SESSION ----------------
if "login" not in st.session_state:
    st.session_state.login = False

if "camera_on" not in st.session_state:
    st.session_state.camera_on = False

if "capture_on" not in st.session_state:
    st.session_state.capture_on = False

if "last_pred" not in st.session_state:
    st.session_state.last_pred = None


# ---------------- LOGIN ----------------
def login():
    st.title("🔐 Login")

    with st.form("login_form"):
        user = st.text_input("Username")
        pwd = st.text_input("Password", type="password")
        submit = st.form_submit_button("Login")

    if submit:
        if user == "admin" and pwd == "admin":
            st.session_state.login = True
            st.rerun()
        else:
            st.error("Invalid credentials")


# ---------------- ATTENDANCE ----------------
def mark_attendance(name):
    file = "attendance.xlsx"
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    if os.path.exists(file):
        df = pd.read_excel(file)
    else:
        df = pd.DataFrame(columns=["Name", "Date", "Time"])

    # Avoid duplicate same day
    if ((df["Name"] == name) & (df["Date"] == date)).any():
        st.warning(f"{name} already marked today")
        return

    new_row = pd.DataFrame([[name, date, time]], columns=["Name","Date","Time"])
    df = pd.concat([df, new_row], ignore_index=True)

    df.to_excel(file, index=False)


# ---------------- TRAIN ----------------
def train_model():
    X, Y = [], []

    if not os.path.exists("images"):
        st.error("No dataset found")
        return

    for person in os.listdir("images"):
        for img in os.listdir(f"images/{person}"):
            path = f"images/{person}/{img}"
            image = cv2.imread(path)

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = gray / 255
            gray = cv2.resize(gray, (100,100)).flatten()

            X.append(gray)
            Y.append(person)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, Y)

    pickle.dump(model, open(MODEL_PATH, "wb"))
    st.success("✅ Model trained successfully!")


def load_model():
    if os.path.exists(MODEL_PATH):
        return pickle.load(open(MODEL_PATH, "rb"))
    return None


# ---------------- CAPTURE ----------------
def capture_faces(name):
    path = f"images/{name}"
    os.makedirs(path, exist_ok=True)

    cap = cv2.VideoCapture(0)
    count = 0

    frame_placeholder = st.empty()
    count_placeholder = st.empty()

    while st.session_state.capture_on and count < 500:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = CASCADE.detectMultiScale(gray, 1.3, 5)

        for x,y,w,h in faces:
            face = gray[y:y+h, x:x+w]
            cv2.imwrite(f"{path}/{count}.jpg", face)
            count += 1

            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)

        count_placeholder.markdown(f"### 📸 Captured: {count} / 500")
        frame_placeholder.image(frame, channels="BGR")

    cap.release()
    st.session_state.capture_on = False
    st.success(f"✅ Done! Total Captured: {count}")


# ---------------- WEBCAM ----------------
def webcam_predict():
    model = load_model()
    if model is None:
        st.warning("Train model first")
        return

    cap = cv2.VideoCapture(0)
    frame_placeholder = st.empty()

    while st.session_state.camera_on:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = CASCADE.detectMultiScale(gray,1.3,5)

        for x,y,w,h in faces:
            face = gray[y:y+h,x:x+w]
            face = face/255
            face = cv2.resize(face,(100,100)).flatten()

            pred = model.predict([face])[0]

            # store last detected
            st.session_state.last_pred = pred

            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)
            cv2.putText(frame,pred,(x,y),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

        frame_placeholder.image(frame, channels="BGR")

    cap.release()


# ---------------- MAIN ----------------
if not st.session_state.login:
    login()

else:
    # -------- HEADER --------
    st.markdown("""
        <div style="
            background-color:#2c3e50;
            padding:15px;
            border-radius:10px;
            text-align:center;
            margin-bottom:20px;
        ">
            <h1 style="color:white;">📋 Attendance System</h1>
        </div>
    """, unsafe_allow_html=True)

    # -------- SIDEBAR --------
    with st.sidebar:
        selected = option_menu(
            menu_title=None,
            options=["Capture Face", "Train Model", "Webcam"],
            icons=["camera", "cpu", "camera-video"],
            default_index=0,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # 📥 Download attendance
        if os.path.exists("attendance.xlsx"):
            with open("attendance.xlsx", "rb") as file:
                st.download_button(
                    label="📥 Download Attendance",
                    data=file,
                    file_name="attendance.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

        st.markdown("<br><br>", unsafe_allow_html=True)

        if st.button("🚪 Logout"):
            st.session_state.login = False
            st.rerun()

    # -------- PAGES --------
    if selected == "Capture Face":
        st.header("📸 Capture Faces")

        name = st.text_input("Enter Name")

        col1, col2 = st.columns(2)

        if col1.button("Start Capture"):
            if name == "":
                st.warning("Enter name")
            else:
                st.session_state.capture_on = True
                capture_faces(name)

        if col2.button("Stop Capture"):
            st.session_state.capture_on = False

    elif selected == "Train Model":
        st.header("🧠 Train Model")

        if st.button("Train Model"):
            train_model()

    elif selected == "Webcam":
        st.header("🎥 Live Webcam")

        col1, col2 = st.columns(2)

        if col1.button("Start Camera"):
            st.session_state.camera_on = True
            webcam_predict()

        if col2.button("Stop Camera"):
            st.session_state.camera_on = False

        st.markdown("---")

        # ✅ Manual attendance button
        if st.button("✅ Mark Attendance"):
            if st.session_state.last_pred:
                mark_attendance(st.session_state.last_pred)
                st.success(f"Attendance marked for {st.session_state.last_pred}")
            else:
                st.warning("No face detected yet")
