import os
import cv2
import csv
import torch
import numpy as np
from datetime import datetime
from PIL import Image
from flask import Flask, render_template, Response, request, redirect, url_for, flash, jsonify
from facenet_pytorch import MTCNN, InceptionResnetV1

app = Flask(__name__)
app.secret_key = "secret-key"  # Needed for flashing messages

# Directories and files
KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

# Create attendance CSV file if it doesn't exist
if not os.path.exists(ATTENDANCE_FILE):
    with open(ATTENDANCE_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Time"])

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Initialize face detector and embedding model
mtcnn = MTCNN(image_size=160, margin=0, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# Dictionary to hold known face embeddings (name: embedding)
known_faces = {}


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
    """Log attendance for the recognized name with current date and time only if not already logged today."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    attendance_today = False

    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r") as f:
            reader = csv.reader(f)
            # Skip header if present
            header = next(reader, None)
            for row in reader:
                # Check if row has at least 2 columns
                if len(row) < 2:
                    continue
                # row[0] is the name and row[1] is the timestamp
                if row[0] == name and row[1].startswith(today_str):
                    attendance_today = True
                    break

    if not attendance_today:
        with open(ATTENDANCE_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        print(f"Attendance marked for {name}")
    else:
        print(f"Attendance for {name} already marked today.")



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
    """Read the last n attendance records from the CSV file."""
    if not os.path.exists(ATTENDANCE_FILE):
        return []

    records = []
    with open(ATTENDANCE_FILE, "r") as f:
        reader = list(csv.DictReader(f))
        # Return the last n records (assuming CSV is in chronological order)
        records = reader[-n:]

    return records

@app.route('/attendance_data')
def attendance_data():
    """Return the last 10 attendance records as JSON."""
    records = get_last_attendance(10)
    return jsonify(records)

@app.route('/')
def index():
    """Main page with live video feed."""
    last_attendance = get_last_attendance(10)
    print(last_attendance)
    return render_template('index.html', attendance_records=last_attendance)


@app.route('/video_feed')
def video_feed():
    """Route for live video feed."""
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/attendance')
def attendance():
    """Read the attendance CSV and display the records."""
    records = []
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "r") as f:
            reader = csv.reader(f)
            next(reader)  # Skip header
            for row in reader:
                records.append({"name": row[0], "time": row[1]})
    return render_template('attendance.html', records=records)


# --------- Face Registration Route ---------
@app.route('/register', methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name")
        if not name:
            flash("Name is required for registration.")
            return redirect(url_for("register"))

        # Capture a frame from the webcam for registration
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            flash("Failed to capture image from webcam.")
            return redirect(url_for("register"))

        # Save the captured frame as an image file named after the provided name
        filename = f"{name}.jpg"
        save_path = os.path.join(KNOWN_FACES_DIR, filename)
        cv2.imwrite(save_path, frame)
        flash(f"Face registered successfully as {filename}.")

        # Reload known faces to update embeddings
        load_known_faces()
        return redirect(url_for("register"))

    return render_template("register.html")


if __name__ == '__main__':
    app.run(debug=True)
