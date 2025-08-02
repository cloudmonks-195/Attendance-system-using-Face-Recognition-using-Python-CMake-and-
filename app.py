import os
import cv2
import numpy as np
import face_recognition
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash
import socket
import sqlite3
import time
import pandas as pd
from datetime import datetime

app = Flask(__name__)
app.secret_key = "your_secret_key"

# Paths
DATABASE = "database.db"
IMAGE_DIR = "Images"
EXCEL_FILE_A = "data.xlsx"
EXCEL_FILE = "attendance.xlsx"
os.makedirs(IMAGE_DIR, exist_ok=True)

# ----------------------- DB Initialization -----------------------
def init_db():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL
    )''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT, contact TEXT, branch TEXT, year TEXT, email TEXT,
        image_path TEXT, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )''')
    conn.commit()
    conn.close()

init_db()

# ----------------------- Load Known Faces -----------------------
def load_known_faces():
    known_faces = {}
    for filename in os.listdir(IMAGE_DIR):
        if filename.endswith(".jpg"):
            path = os.path.join(IMAGE_DIR, filename)
            img = face_recognition.load_image_file(path)
            encodings = face_recognition.face_encodings(img)
            if encodings:
                name_key = filename.split('.')[0].rsplit('_', 1)[0]
                known_faces[name_key] = encodings[0]
    return known_faces

known_faces = load_known_faces()

# ----------------------- Routes -----------------------
@app.route("/")
def home():
    if 'username' not in session:
        return redirect(url_for("login"))
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        try:
            cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
            conn.commit()
            flash("Registration successful. Please login.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Username already exists.", "danger")
        finally:
            conn.close()
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
        user = cursor.fetchone()
        conn.close()
        if user:
            session["username"] = username
            return redirect(url_for("home"))
        else:
            flash("Invalid credentials.", "danger")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.pop("username", None)
    flash("Logged out successfully.", "success")
    return redirect(url_for("login"))

@app.route("/capture", methods=["POST"])
def capture():
    if 'username' not in session:
        return jsonify({"status": "error", "message": "Unauthorized access"}), 401

    name = request.form.get("name")
    contact = request.form.get("contact")
    branch = request.form.get("branch")
    year = request.form.get("year")
    email = request.form.get("email")

    if not all([name, contact, branch, year, email]):
        return jsonify({"status": "error", "message": "Please fill in all fields"}), 400

    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        return jsonify({"status": "error", "message": "Failed to capture image"})

    filename = f"{name}_{int(time.time())}.jpg"
    path = os.path.join(IMAGE_DIR, filename)
    cv2.imwrite(path, frame)

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO students (name, contact, branch, year, email, image_path) VALUES (?, ?, ?, ?, ?, ?)",
                   (name, contact, branch, year, email, path))
    conn.commit()
    conn.close()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    data = {
        "Timestamp": [timestamp],
        "Name": [name],
        "Contact": [contact],
        "Branch": [branch],
        "Year": [year],
        "Email": [email],
        "Image_Path": [path]
    }
    df_new = pd.DataFrame(data)
    if os.path.exists(EXCEL_FILE_A):
        df_existing = pd.read_excel(EXCEL_FILE_A)
        df_final = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_final = df_new
    df_final.to_excel(EXCEL_FILE_A, index=False)

    global known_faces
    known_faces = load_known_faces()

    return jsonify({"status": "success", "message": f"Face enrolled and saved for {name}."})

@app.route("/recognize", methods=["POST"])
def recognize():
    if 'username' not in session:
        return jsonify({"status": "error", "message": "Unauthorized access"}), 401

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, locations)

        for enc in encodings:
            for name, known_enc in known_faces.items():
                match = face_recognition.compare_faces([known_enc], enc, tolerance=0.5)
                if match[0]:
                    cap.release()
                    cv2.destroyAllWindows()

                    now = datetime.now()
                    df_row = pd.DataFrame([{
                        "Date": now.strftime("%Y-%m-%d"),
                        "Time": now.strftime("%H:%M:%S"),
                        "Name": name,
                        "Status": "Present ✅"
                    }])

                    if os.path.exists(EXCEL_FILE):
                        df = pd.read_excel(EXCEL_FILE)
                        df = pd.concat([df, df_row], ignore_index=True)
                    else:
                        df = df_row
                    df.to_excel(EXCEL_FILE, index=False)

                    return jsonify({
                        "status": "success",
                        "message": f"WELCOME {name}, Attendance Done ✅ Saved to Excel",
                        "details": {
                            "name": name,
                            "date": now.strftime("%Y-%m-%d"),
                            "time": now.strftime("%H:%M:%S"),
                            "status": "Present ✅"
                        }
                    })

        cv2.imshow("Recognizing...", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return jsonify({"status": "failed", "message": "Face not recognized"})

# ----------------------- Main -----------------------
if __name__ == "__main__":
    hostname = socket.gethostname()
    ip = socket.gethostbyname(hostname)
    print(f"App running at: http://{ip}:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
