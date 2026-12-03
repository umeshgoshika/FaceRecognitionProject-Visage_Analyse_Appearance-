import os
import cv2
import torch
import numpy as np
from datetime import datetime
from PIL import Image
from flask import Flask, render_template, Response, request, redirect, url_for, flash, jsonify
from facenet_pytorch import MTCNN, InceptionResnetV1
import pandas as pd
import time
from openpyxl import Workbook, load_workbook

app = Flask(__name__)
app.secret_key = "secret-key"  # Needed for flashing messages

# Directories and files
KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"
ATTENDANCE_FILE_1 = "attendance.xlsx"
REGISTRATION_FILE = "registrations.xlsx"
# REGISTRATION_FILE = "registrations.xlx"
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

# Adjust the date format to match your CSV's date/time format.
DATE_FORMAT = "%Y-%m-%d"  # If your CSV uses a full datetime, adjust accordingly (e.g., "%Y-%m-%d %H:%M:%S")

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Initialize face detector and embedding model
mtcnn = MTCNN(image_size=160, margin=0, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# Dictionary to hold known face embeddings (name: embedding)
known_faces = {}


def get_student_info(unique_id):
    response_dict = {}
    if not os.path.exists(REGISTRATION_FILE):
        return response_dict
    else:
        registrations_df = pd.read_excel(REGISTRATION_FILE, engine="openpyxl")
        if "unique_id" in registrations_df.columns:
            registrations_df["unique_id"] = registrations_df["unique_id"].astype("str")
            temp_registrations_df = registrations_df[registrations_df["unique_id"].isin([str(unique_id)])]
            if len(temp_registrations_df) > 0:
                response_dict = {"name": temp_registrations_df.iloc[0]["Full Name"],
                                 "id": temp_registrations_df.iloc[0]["ID"]}

    return response_dict


def load_known_faces():
    """Loads registered faces from KNOWN_FACES_DIR and computes embeddings."""
    global known_faces
    known_faces = {}
    for filename in os.listdir(KNOWN_FACES_DIR):
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(KNOWN_FACES_DIR, filename)
            name = os.path.splitext(filename)[0]
            img = Image.open(path)
            face = mtcnn(img)
            if face is not None:
                face = face.unsqueeze(0).to(device)
                with torch.no_grad():
                    embedding = resnet(face)
                known_faces[name] = embedding
    print("Loaded known faces:", list(known_faces.keys()))


# Load known faces at startup
load_known_faces()


def cosine_similarity(emb1, emb2):
    emb1_np = emb1.cpu().numpy()
    emb2_np = emb2.cpu().numpy()
    return np.dot(emb1_np, emb2_np.T) / (np.linalg.norm(emb1_np) * np.linalg.norm(emb2_np))


def mark_attendance(name):
    student_info_dict = get_student_info(name)
    if len(student_info_dict) > 0:
        """Log attendance for the recognized name with current date and time only if not already logged today in an XLSX file."""
        today = datetime.now().date()  # Use date type for comparison
        attendance_today = False

        # If the XLSX file exists, load it; otherwise, create an empty DataFrame.
        if os.path.exists(ATTENDANCE_FILE_1):
            # Ensure we parse dates in the "current_time" column
            live_attendance_df = pd.read_excel(ATTENDANCE_FILE_1, engine="openpyxl", parse_dates=["current_time"])
        else:
            live_attendance_df = pd.DataFrame(columns=["unique_id", "current_time"])

        # Check if there's already an entry for the student today.
        if not live_attendance_df.empty:
            # Ensure the unique_id column is treated as string.
            live_attendance_df["unique_id"] = live_attendance_df["unique_id"].astype(str)
            # Create a boolean mask: matching student id and current_time date equals today's date.
            mask = (live_attendance_df["unique_id"] == str(name)) & (
                        live_attendance_df["current_time"].dt.date == today)
            if mask.any():
                attendance_today = True

        if not attendance_today:
            # Append a new row with the current date and time.
            current_time = datetime.now()
            # new_entry = {"unique_id": str(name), "current_time": current_time}
            student_info_dict["unique_id"] = str(name)
            student_info_dict["current_time"] = current_time
            live_attendance_df = pd.concat([live_attendance_df, pd.DataFrame([student_info_dict])], ignore_index=True)
            # Save the updated DataFrame back to Excel.
            live_attendance_df.to_excel(ATTENDANCE_FILE_1, index=False, engine="openpyxl")
            print(f"Attendance marked for {name}")
        else:
            print(f"Attendance for {name} already marked today.")
    else:
        print(f"User for {name} not found.")


def gen_frames():
    """Video streaming generator function for attendance."""
    cap = cv2.VideoCapture(0)  # Use 0 for the default webcam

    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            # Convert frame from BGR to RGB for face detection
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)

            # Detect face using MTCNN
            face = mtcnn(pil_img)
            recognized_name = None
            if face is not None:
                face_batch = face.unsqueeze(0).to(device)
                with torch.no_grad():
                    emb = resnet(face_batch)
                # Compare with each known face embedding
                for name, known_emb in known_faces.items():
                    sim = cosine_similarity(emb, known_emb)
                    # Adjust threshold as needed (0.7 is an example)
                    if sim > 0.7:
                        recognized_name = name
                        mark_attendance(name)
                        break

                # If a face is recognized, display the name on the frame
                if recognized_name:
                    cv2.putText(frame, recognized_name, (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 255, 0), 2, cv2.LINE_AA)

            # Encode the processed frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    cap.release()


def get_last_attendance(n=10):
    """Read the last n attendance records from the XLSX file."""
    if not os.path.exists(ATTENDANCE_FILE_1):
        return []

    wb = load_workbook(ATTENDANCE_FILE_1)
    ws = wb.active

    records = []
    # Iterate over rows starting from row 2 (skip header)
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row and len(row) >= 2:
            records.append({"Name": row[0], "Time": row[1]})

    # Return the last n records (assuming XLSX rows are in chronological order)
    return records[-n:]


@app.route('/attendance_data')
def attendance_data():
    """Return the last 10 attendance records as JSON."""
    records = get_last_attendance(10)
    return jsonify(records)


@app.route('/')
def index():
    """Main page with live video feed."""
    last_attendance = []
    # last_attendance = get_last_attendance(10)
    print(last_attendance)
    return render_template('index.html', attendance_records=last_attendance)


@app.route('/video_feed')
def video_feed():
    """Route for live video feed."""
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/attendance')
def attendance():
    """Read the attendance CSV and display records filtered by a date range if provided."""
    records = []
    from_date_str = request.args.get("from")
    to_date_str = request.args.get("to")

    # Parse the query parameters if provided
    from_date = None
    to_date = None
    try:
        if from_date_str:
            from_date = datetime.strptime(from_date_str, DATE_FORMAT)
        if to_date_str:
            to_date = datetime.strptime(to_date_str, DATE_FORMAT)
    except ValueError:
        # Handle error for invalid date formats.
        return "Invalid date format. Please use YYYY-MM-DD.", 400
    records = []
    if os.path.exists(ATTENDANCE_FILE_1):
        attendance_df = pd.read_excel(ATTENDANCE_FILE_1, engine="openpyxl")
        if len(attendance_df) > 0:
            if from_date and to_date:
                if "current_time" in attendance_df.columns:
                    attendance_df = attendance_df[
                        (attendance_df["current_time"] >= from_date.replace(hour=0, minute=0, second=0)) &
                        (attendance_df["current_time"] <= to_date.replace(hour=23, minute=59, second=59))
                        ]

            records = attendance_df.to_dict("records")
    return render_template('attendance.html', records=records, from_date=from_date_str, to_date=to_date_str)


# --------- Face Registration Route ---------
@app.route('/register', methods=["GET", "POST"])
def register():
    if request.method == "POST":
        full_name = request.form.get("full_name")
        uid = request.form.get("id")  # Unique ID number
        mobile = request.form.get("mobile")
        branch = request.form.get("branch")

        # Check that all required fields are provided
        if not (full_name and uid and mobile and branch):
            flash("All fields are required for registration.")
            return redirect(url_for("register"))

        if os.path.exists(REGISTRATION_FILE):
            try:
                df = pd.read_excel(REGISTRATION_FILE, engine='openpyxl')
                if not df.empty:
                    if "ID" in df.columns:
                        df["ID"] = df["ID"].astype("str")
                    temp_df = df[df["ID"].isin([uid, str(uid)])]
                    if len(temp_df):
                        flash("A registration with this ID already exists.")
                        return redirect(url_for("register"))
            except Exception as e:
                flash("Error reading registration file: " + str(e))
                return redirect(url_for("register"))

        # Capture a frame from the webcam for registration
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            flash("Failed to capture image from webcam.")
            return redirect(url_for("register"))

        # Use MTCNN to detect a face in the captured frame
        # Convert the frame from BGR to RGB before detection
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face = mtcnn(rgb_frame)
        if face is None:
            flash("No face detected. Please try again with a clear face view.")
            return redirect(url_for("register"))

        # Save the captured frame as an image file using the unique ID
        file_name_uid = str(int(time.time() * 1000000))
        filename = f"{file_name_uid}.jpg"
        save_path = os.path.join(KNOWN_FACES_DIR, filename)
        cv2.imwrite(save_path, frame)

        new_data = {
            "Full Name": [full_name],
            "ID": [str(uid)],
            "Mobile": [mobile],
            "Branch": [branch],
            "Image Filename": [filename],
            "unique_id": [file_name_uid]
        }

        # Check if the Excel file already exists
        if os.path.exists(REGISTRATION_FILE):
            # Read existing data
            df = pd.read_excel(REGISTRATION_FILE, engine='openpyxl')
            # Append the new row
            df = pd.concat([pd.DataFrame(new_data), df], ignore_index=True)
        else:
            # Create a new DataFrame with headers
            df = pd.DataFrame(new_data)
        # Save the updated DataFrame back to Excel
        df.to_excel(REGISTRATION_FILE, index=False, engine='openpyxl')
        flash(f"Face registered successfully as {full_name}.", "success")
        # Reload known faces to update embeddings
        load_known_faces()
        return redirect(url_for("register"))

    return render_template("register.html")


if __name__ == '__main__':
    app.run(debug=True)
