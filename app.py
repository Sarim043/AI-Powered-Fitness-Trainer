from flask import Flask, render_template, Response, request, redirect, url_for, flash, session, jsonify, send_file
from flask_sqlalchemy import SQLAlchemy
from flask_session import Session
from flask_mail import Mail, Message
from itsdangerous import URLSafeTimedSerializer
import cv2
import numpy as np
import mediapipe as mp
import threading
from groq import Groq
import re
import pandas as pd
import io
import base64
from flask_cors import CORS
import random
import calendar
from datetime import datetime, time
import time
import requests
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


# Initialize the Flask application
app = Flask(__name__)
CORS(app)  # Enable Cross-Origin Requests

# Configure the SQLite database
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///gym_app.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Initialize the serializer
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'your_secret_key')  # Ensure the secret key is the same as used for session
serializer = URLSafeTimedSerializer(app.secret_key)
app.config["SESSION_TYPE"] = "filesystem"
app.config["MAIL_SERVER"] = "smtp.gmail.com"
app.config["MAIL_PORT"] = 587
app.config["MAIL_USE_TLS"] = True
app.config["MAIL_USERNAME"] = os.getenv('MAIL_USERNAME')  # Replace with your email
app.config["MAIL_PASSWORD"] = os.getenv('MAIL_PASSWORD')  # Replace with your email password
mail = Mail(app)
Session(app)

# Initialize the Groq client
client = Groq(api_key=os.getenv('GROQ_API_KEY'))

# Define the User model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)
    name = db.Column(db.String(100))
    weight = db.Column(db.Float)
    height = db.Column(db.Float)
    waist = db.Column(db.Float)
    age = db.Column(db.Integer)

# Define the Attendance model
class Attendance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), nullable=False)
    date = db.Column(db.Date, nullable=False)
    login_time = db.Column(db.Time, nullable=False)
    logout_time = db.Column(db.Time, nullable=True)
    duration = db.Column(db.String(20), nullable=True)
    session_id = db.Column(db.String(100), unique=True, nullable=False)

# Define the Conversation model
class Conversation(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    user_message = db.Column(db.String(500), nullable=False)
    bot_response = db.Column(db.String(500), nullable=False)

# Create the database and tables
with app.app_context():
    db.create_all()
    # Ensure guest user exists
    if not User.query.filter_by(username='guest').first():
        guest_user = User(
            username='guest', 
            email='guest@example.com', 
            password='password', 
            name='Guest User',
            weight=70.0,
            height=1.75,
            waist=80.0,
            age=25
        )
        db.session.add(guest_user)
        db.session.commit()

# Initialize conversation with system message
messages = [{
    "role": "system",
    "content": """You are a professional gym instructor that creates detailed, personalized gym exercise schedules.
    When updating a schedule, completely replace the old schedule with the new one.

    For each exercise session, always provide:
    1. Specific time slot
    2. Detailed list of exercises with sets and reps
    3. Proper duration for each exercise
    4. Rest periods
    5. Warm-up and cool-down routines
    6. Intensity level

    Format your response consistently like this:
    Monday:
    Time: 9:00 AM
    Warm-up: 10 minutes light cardio, dynamic stretching
    Main Exercises:
    - Bench Press: 4 sets x 10 reps (60-90 sec rest)
    - Incline Dumbbell Press: 3 sets x 12 reps (60 sec rest)
    Cool-down: 5 minutes static stretching
    Total Duration: 60 minutes
    Intensity: Moderate to High"""
}]

# Store the current schedule in memory
current_schedule = {}

class ExerciseTracker:
    def __init__(self):
        # MediaPipe Pose initialization
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5)
        self.mp_drawing = mp.solutions.drawing_utils

        # Exercise tracking variables
        self.counter = 0
        self.stage = None
        self.progress = 0
        self.start_time = 0
        self.exercise_time = 0
        self.feedback = ""
        self.rep_progress = 0
        self.current_exercise = None

    def reset_counters(self):
        """Reset all tracking metrics"""
        self.counter = 0
        self.stage = None
        self.progress = 0
        self.start_time = 0
        self.exercise_time = 0
        self.feedback = ""
        self.rep_progress = 0

    def calculate_angle(self, point1, point2, point3):
        """Calculate angle between three points"""
        point1 = np.array(point1)
        point2 = np.array(point2)
        point3 = np.array(point3)

        radians = np.arctan2(point3[1]-point2[1], point3[0]-point2[0]) - \
                 np.arctan2(point1[1]-point2[1], point1[0]-point2[0])
        angle = np.abs(radians*180.0/np.pi)

        if angle > 180.0:
            angle = 360 - angle

        return angle

    def pushup_detection(self, landmarks):
        """Detect push-up form and count reps"""
        shoulder = [landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                   landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        elbow = [landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                 landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
        wrist = [landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value].y]
        hip = [landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].x,
               landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].y]

        arm_angle = self.calculate_angle(shoulder, elbow, wrist)
        back_angle = self.calculate_angle(shoulder, hip,
                                        [landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                                         landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value].y])

        correct_form = True

        if abs(back_angle - 180) > 15:
            self.feedback = "Straighten your back!"
            correct_form = False
        elif arm_angle < 70:
            self.feedback = "Push up, you're too low"
            correct_form = False
        elif arm_angle > 160:
            self.feedback = "Lower down slowly"
            self.stage = "up"
            self.rep_progress = 0
        else:
            self.feedback = "Good form, keep going!"
            self.rep_progress = ((160 - arm_angle) / 90) * 100

        if arm_angle < 90 and self.stage == 'up':
            self.stage = "down"
            self.counter += 1
            self.progress = min(100, (self.counter / 10) * 100)

        return correct_form, "UP" if self.stage == "up" else "DOWN"

    def squat_detection(self, landmarks):
        """Detect squat form and count reps"""
        hip = [landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].x,
               landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].y]
        knee = [landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value].x,
               landmarks[self.mp_pose.PoseLandmark.LEFT_KNEE.value].y]
        ankle = [landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value].y]

        knee_angle = self.calculate_angle(hip, knee, ankle)
        correct_form = True

        if knee_angle < 70:
            self.feedback = "Too low, come up!"
            correct_form = False
        elif knee_angle > 170:
            self.feedback = "Squat down"
            self.stage = "up"
            self.rep_progress = 0
        else:
            self.feedback = "Good form, keep going!"
            self.rep_progress = ((170 - knee_angle) / 100) * 100

        if knee_angle < 100 and self.stage == 'up':
            self.stage = "down"
            self.counter += 1
            self.progress = min(100, (self.counter / 10) * 100)

        return correct_form, "UP" if self.stage == "up" else "DOWN"

    def plank_detection(self, landmarks):
        """Detect plank form and track time"""
        if self.start_time == 0:
            self.start_time = time.time()

        self.exercise_time = int(time.time() - self.start_time)
        self.progress = min(100, (self.exercise_time / 60) * 100)

        shoulder = [landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                   landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        hip = [landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].x,
               landmarks[self.mp_pose.PoseLandmark.LEFT_HIP.value].y]
        ankle = [landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                landmarks[self.mp_pose.PoseLandmark.LEFT_ANKLE.value].y]

        angle = self.calculate_angle(shoulder, hip, ankle)

        if abs(angle - 180) > 15:
            self.feedback = "Straighten your back!"
            correct_form = False
        else:
            self.feedback = "Perfect form, hold it!"
            correct_form = True

        self.rep_progress = self.progress
        return correct_form, ""

    def pullup_detection(self, landmarks):
        """Detect pull-up form and count reps"""
        shoulder = [landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                   landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        elbow = [landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                 landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
        wrist = [landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value].y]

        arm_angle = self.calculate_angle(shoulder, elbow, wrist)
        correct_form = True

        if arm_angle > 160:
            self.feedback = "Pull yourself up!"
            self.stage = "down"
            self.rep_progress = 0
        elif arm_angle < 45:
            self.feedback = "Lower down slowly"
            self.stage = "up"
            self.rep_progress = 100
        else:
            self.feedback = "Good form, keep going!"
            self.rep_progress = ((160 - arm_angle) / 115) * 100

        if arm_angle < 45 and self.stage == 'down':
            self.stage = "up"
            self.counter += 1
            self.progress = min(100, (self.counter / 10) * 100)

        return correct_form, "UP" if self.stage == "up" else "DOWN"

    def biceps_curl_detection(self, landmarks):
        """Detect biceps curl form and count reps"""
        shoulder = [landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                   landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
        elbow = [landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                landmarks[self.mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
        wrist = [landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                landmarks[self.mp_pose.PoseLandmark.LEFT_WRIST.value].y]

        arm_angle = self.calculate_angle(shoulder, elbow, wrist)
        correct_form = True

        # Initialize stage if None
        if self.stage is None:
            self.stage = "down"

        if arm_angle > 160:
            self.feedback = "Start the curl"
            self.stage = "down"
            self.rep_progress = 0
            correct_form = True
        elif arm_angle < 45:
            self.feedback = "Lower the weight slowly"
            if self.stage == "down":
                self.stage = "up"
                self.counter += 1
                self.progress = min(100, (self.counter / 10) * 100)
            self.rep_progress = 100
            correct_form = True
        else:
            self.feedback = "Keep going, maintain form!"
            self.rep_progress = ((160 - arm_angle) / 115) * 100
            correct_form = True

        return correct_form, "UP" if self.stage == "up" else "DOWN"

class Camera:
    def __init__(self):
        self.camera = cv2.VideoCapture(0)
        self.lock = threading.Lock()
        self.running = True

    def __del__(self):
        self.running = False
        self.camera.release()

    def get_frame(self):
        success, frame = self.camera.read()
        if not success:
            return None
        return frame

# Global tracker and camera instances
tracker = ExerciseTracker()
camera = Camera()

def gen_frames():
    """Generate frames for video streaming"""
    while camera.running:
        with camera.lock:
            frame = camera.get_frame()
            if frame is None:
                continue

            frame = cv2.flip(frame, 1)
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = tracker.pose.process(image)

            if results.pose_landmarks:
                tracker.mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    tracker.mp_pose.POSE_CONNECTIONS,
                    tracker.mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                    tracker.mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
                )

                correct_form = False
                movement_state = ""

                # Exercise detection based on current exercise
                if tracker.current_exercise == "Push-ups":
                    correct_form, movement_state = tracker.pushup_detection(results.pose_landmarks.landmark)
                elif tracker.current_exercise == "Squats":
                    correct_form, movement_state = tracker.squat_detection(results.pose_landmarks.landmark)
                elif tracker.current_exercise == "Plank":
                    correct_form, movement_state = tracker.plank_detection(results.pose_landmarks.landmark)
                elif tracker.current_exercise == "Pull-ups":
                    correct_form, movement_state = tracker.pullup_detection(results.pose_landmarks.landmark)
                elif tracker.current_exercise == "Biceps Curl":
                    correct_form, movement_state = tracker.biceps_curl_detection(results.pose_landmarks.landmark)

                # Draw progress bar
                bar_height = int(frame.shape[0] * (tracker.rep_progress / 100))
                bar_y = frame.shape[0] - bar_height
                color = (0, 255, 0) if correct_form else (0, 0, 255)
                cv2.rectangle(frame, (0, bar_y), (20, frame.shape[0]), color, -1)

                # Add text information
                cv2.putText(frame, f'Exercise: {tracker.current_exercise}', (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                if tracker.current_exercise == "Plank":
                    cv2.putText(frame, f'Time: {tracker.exercise_time}s', (10, 70),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                else:
                    cv2.putText(frame, f'Reps: {tracker.counter}', (10, 70),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                cv2.putText(frame, f'Feedback: {tracker.feedback}', (10, 110),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                cv2.putText(frame, f'Stage: {movement_state}', (10, 150),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# Google Fit Integration
CLIENT_ID = os.getenv('GOOGLE_CLIENT_ID')
CLIENT_SECRET = os.getenv('GOOGLE_CLIENT_SECRET')
REDIRECT_URI = 'http://localhost:5000/callback'
AUTH_URL = 'https://accounts.google.com/o/oauth2/v2/auth'
TOKEN_URL = 'https://oauth2.googleapis.com/token'
DATA_SOURCE_URL = 'https://www.googleapis.com/fitness/v1/users/me/dataset:aggregate'
SESSION_URL = 'https://www.googleapis.com/fitness/v1/users/me/sessions'


@app.route('/', methods=['GET', 'POST'])
def home():
    username = 'guest'
    user = User.query.filter_by(username=username).first()

    if request.method == 'POST':
        # Retrieve form data
        user.name = request.form.get('name')
        user.weight = request.form.get('weight')
        height_str = request.form.get('height')
        user.waist = request.form.get('waist')
        user.age = request.form.get('age')

        try:
            user.height = float(height_str)
        except (ValueError, TypeError):
            flash("Invalid height entered. Please enter a number.", "error")
            return redirect(url_for('home'))

        db.session.commit()
    
    # Pre-mark attendance for guest on entry if not marked for today
    mark_attendance_internal(username)

    return render_template('index.html', user_data=user)

# Authentication routes removed for direct access

@app.route('/posture-correction')
def posture_correction():
    return render_template('posture_correction.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/set_exercise', methods=['POST'])
def set_exercise():
    data = request.json
    tracker.current_exercise = data['exercise']
    tracker.reset_counters()
    return jsonify({'status': 'success'})

@app.route('/reset_counter', methods=['POST'])
def reset_counter():
    tracker.reset_counters()
    return jsonify({'status': 'success'})

@app.route('/get_stats')
def get_stats():
    return jsonify({
        'counter': tracker.counter,
        'exercise': tracker.current_exercise,
        'exercise_time': tracker.exercise_time,
        'feedback': tracker.feedback
    })

@app.route('/workout-tracking')
def workout_tracking():
    return render_template('home.html')


@app.route('/log')
def log():
    # Comprehensive set of scopes for all Google Fit data
    scopes = [
        'https://www.googleapis.com/auth/fitness.activity.read',
        'https://www.googleapis.com/auth/fitness.heart_rate.read',
        'https://www.googleapis.com/auth/fitness.location.read',
        'https://www.googleapis.com/auth/fitness.body.read',
        'https://www.googleapis.com/auth/fitness.blood_glucose.read',
        'https://www.googleapis.com/auth/fitness.blood_pressure.read',
        'https://www.googleapis.com/auth/fitness.body_temperature.read',
        'https://www.googleapis.com/auth/fitness.oxygen_saturation.read',
        'https://www.googleapis.com/auth/fitness.nutrition.read',
        'https://www.googleapis.com/auth/fitness.sleep.read'
    ]

    scope = ' '.join(scopes)
    oauth_url = (
        f'{AUTH_URL}?response_type=code&client_id={CLIENT_ID}'
        f'&redirect_uri={REDIRECT_URI}&scope={scope}&access_type=offline&prompt=consent'
    )
    return redirect(oauth_url)

@app.route('/callback')
def callback():
    code = request.args.get('code')
    data = {
        'code': code,
        'client_id': CLIENT_ID,
        'client_secret': CLIENT_SECRET,
        'redirect_uri': REDIRECT_URI,
        'grant_type': 'authorization_code'
    }
    response = requests.post(TOKEN_URL, data=data)
    token_info = response.json()
    session['access_token'] = token_info.get('access_token')
    return redirect('/dashboard')

@app.route('/dashboard')
def dashboard():
    token = session.get('access_token')
    if not token:
        return redirect('/log')

    end_time = int(time.time() * 1000)
    start_time = end_time - 7 * 24 * 60 * 60 * 1000  # last 7 days

    # Dictionary to store all fitness data
    fitness_data = {}

    # Core metrics
    fitness_data['steps'] = get_fitness_data(token, "com.google.step_count.delta", start_time, end_time)
    fitness_data['heart_rate'] = get_heart_rate_data(token, start_time, end_time)
    fitness_data['distance_km'] = round(get_fitness_data(token, "com.google.distance.delta", start_time, end_time) / 1000, 2)
    fitness_data['calories'] = round(get_fitness_data(token, "com.google.calories.expended", start_time, end_time), 0)

    # Activity minutes (moderate + vigorous)
    fitness_data['active_minutes'] = int(get_fitness_data(token, "com.google.active_minutes", start_time, end_time))

    # Body stats
    fitness_data['weight_kg'] = get_body_weight(token, start_time, end_time)
    fitness_data['height_m'] = get_height(token, start_time, end_time)

    # Calculate BMI if both weight and height are available
    if fitness_data['weight_kg'] > 0 and fitness_data['height_m'] > 0:
        fitness_data['bmi'] = round(fitness_data['weight_kg'] / (fitness_data['height_m'] * fitness_data['height_m']), 1)
    else:
        fitness_data['bmi'] = 0

    # Sleep data
    sleep_data = get_sleep_data(token, start_time, end_time)
    fitness_data.update(sleep_data)

    # Blood pressure, oxygen, glucose, etc.
    fitness_data['blood_pressure'] = get_blood_pressure(token, start_time, end_time)
    fitness_data['oxygen_saturation'] = get_oxygen_saturation(token, start_time, end_time)
    fitness_data['blood_glucose'] = get_blood_glucose(token, start_time, end_time)

    # Get activity segments
    fitness_data['activities'] = get_activity_segments(token, start_time, end_time)

    # Format date range for display
    start_date = datetime.fromtimestamp(start_time / 1000).strftime('%Y-%m-%d')
    end_date = datetime.fromtimestamp(end_time / 1000).strftime('%Y-%m-%d')
    fitness_data['date_range'] = f"{start_date} to {end_date}"

    return render_template('dashboard.html', **fitness_data)

def get_fitness_data(token, data_type, start_time, end_time):
    """Helper function to fetch different types of fitness data"""
    payload = {
        "aggregateBy": [{"dataTypeName": data_type}],
        "bucketByTime": {"durationMillis": 86400000},  # Daily buckets
        "startTimeMillis": start_time,
        "endTimeMillis": end_time
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

    response = requests.post(DATA_SOURCE_URL, headers=headers, json=payload)

    if response.status_code != 200:
        print(f"Error fetching {data_type}: {response.status_code}, {response.text}")
        return 0

    data = response.json()
    total = 0

    for bucket in data.get("bucket", []):
        for dataset in bucket.get("dataset", []):
            for point in dataset.get("point", []):
                for value in point.get("value", []):
                    if "intVal" in value:
                        total += value.get("intVal", 0)
                    elif "fpVal" in value:
                        total += value.get("fpVal", 0)

    return total

def get_heart_rate_data(token, start_time, end_time):
    """Get heart rate data with min, max, and average"""
    payload = {
        "aggregateBy": [{"dataTypeName": "com.google.heart_rate.bpm"}],
        "bucketByTime": {"durationMillis": 86400000},  # Daily buckets
        "startTimeMillis": start_time,
        "endTimeMillis": end_time
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

    response = requests.post(DATA_SOURCE_URL, headers=headers, json=payload)

    if response.status_code != 200:
        print(f"Error fetching heart rate: {response.status_code}, {response.text}")
        return {"avg": 0, "min": 0, "max": 0, "resting": 0}

    data = response.json()

    total = 0
    count = 0
    min_hr = 999
    max_hr = 0

    for bucket in data.get("bucket", []):
        for dataset in bucket.get("dataset", []):
            for point in dataset.get("point", []):
                for value in point.get("value", []):
                    hr = value.get("fpVal", 0)
                    if hr > 0:
                        total += hr
                        count += 1
                        min_hr = min(min_hr, hr)
                        max_hr = max(max_hr, hr)

    avg_hr = round(total / max(count, 1))

    # If no heart rate data was found, reset min to 0
    min_hr = min_hr if min_hr < 999 else 0

    # Get resting heart rate (using a simplified approach)
    resting_hr = min_hr if min_hr > 0 else avg_hr

    return {
        "avg": avg_hr,
        "min": round(min_hr),
        "max": round(max_hr),
        "resting": round(resting_hr)
    }

def get_body_weight(token, start_time, end_time):
    """Get user's body weight in kg"""
    payload = {
        "aggregateBy": [{"dataTypeName": "com.google.weight"}],
        "bucketByTime": {"durationMillis": 86400000 * 7},  # One week bucket
        "startTimeMillis": start_time,
        "endTimeMillis": end_time
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

    response = requests.post(DATA_SOURCE_URL, headers=headers, json=payload)

    if response.status_code != 200:
        print(f"Error fetching weight: {response.status_code}, {response.text}")
        return 0

    data = response.json()

    # Find the most recent weight measurement
    latest_weight = 0
    latest_time = 0

    for bucket in data.get("bucket", []):
        for dataset in bucket.get("dataset", []):
            for point in dataset.get("point", []):
                # Convert string to int if needed before division
                start_time_nanos = point.get("startTimeNanos", 0)
                if isinstance(start_time_nanos, str):
                    point_time = int(start_time_nanos) // 1000000  # Convert to millis
                else:
                    point_time = start_time_nanos // 1000000  # Convert to millis

                if point_time > latest_time:
                    for value in point.get("value", []):
                        if "fpVal" in value:
                            latest_weight = value.get("fpVal", 0)
                            latest_time = point_time

    return round(latest_weight, 1)

def get_height(token, start_time, end_time):
    """Get user's height in meters"""
    payload = {
        "aggregateBy": [{"dataTypeName": "com.google.height"}],
        "bucketByTime": {"durationMillis": 86400000 * 7},  # One week bucket
        "startTimeMillis": start_time,
        "endTimeMillis": end_time
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

    response = requests.post(DATA_SOURCE_URL, headers=headers, json=payload)

    if response.status_code != 200:
        print(f"Error fetching height: {response.status_code}, {response.text}")
        return 0

    data = response.json()

    # Find the most recent height measurement
    latest_height = 0
    latest_time = 0

    for bucket in data.get("bucket", []):
        for dataset in bucket.get("dataset", []):
            for point in dataset.get("point", []):
                # Convert string to int if needed before division
                start_time_nanos = point.get("startTimeNanos", 0)
                if isinstance(start_time_nanos, str):
                    point_time = int(start_time_nanos) // 1000000  # Convert to millis
                else:
                    point_time = start_time_nanos // 1000000  # Convert to millis

                if point_time > latest_time:
                    for value in point.get("value", []):
                        if "fpVal" in value:
                            latest_height = value.get("fpVal", 0)
                            latest_time = point_time

    return round(latest_height, 2)

def get_sleep_data(token, start_time, end_time):
    """Get sleep data including duration and quality"""
    headers = {
        "Authorization": f"Bearer {token}"
    }

    # Query for sleep sessions
    params = {
        "startTime": datetime.fromtimestamp(start_time / 1000).strftime('%Y-%m-%d') + "T00:00:00Z",
        "endTime": datetime.fromtimestamp(end_time / 1000).strftime('%Y-%m-%d') + "T23:59:59Z",
        "activityType": "72" # 72 is the activity type for sleep
    }

    response = requests.get(SESSION_URL, headers=headers, params=params)

    if response.status_code != 200:
        print(f"Error fetching sleep data: {response.status_code}, {response.text}")
        return {"avg_sleep_hours": 0, "sleep_score": 0}

    sleep_data = response.json()
    sessions = sleep_data.get("session", [])

    if not sessions:
        return {"avg_sleep_hours": 0, "sleep_score": 0}

    total_sleep_duration = 0
    session_count = 0

    for session in sessions:
        start_time_millis = int(session.get("startTimeMillis", 0))
        end_time_millis = int(session.get("endTimeMillis", 0))
        duration_millis = end_time_millis - start_time_millis
        duration_hours = duration_millis / (1000 * 60 * 60)

        # Only count sessions longer than 1 hour (to filter out naps)
        if duration_hours > 1:
            total_sleep_duration += duration_hours
            session_count += 1

    avg_sleep_hours = round(total_sleep_duration / max(session_count, 1), 1)

    # Calculate a simple sleep score (completely arbitrary for demonstration)
    # Good sleep is between 7-9 hours
    if avg_sleep_hours >= 7 and avg_sleep_hours <= 9:
        sleep_score = 100
    elif avg_sleep_hours >= 6 and avg_sleep_hours < 7:
        sleep_score = 80
    elif avg_sleep_hours > 9 and avg_sleep_hours <= 10:
        sleep_score = 80
    elif avg_sleep_hours >= 5 and avg_sleep_hours < 6:
        sleep_score = 60
    elif avg_sleep_hours > 10:
        sleep_score = 60
    else:
        sleep_score = 40

    return {
        "avg_sleep_hours": avg_sleep_hours,
        "sleep_score": sleep_score
    }

def get_blood_pressure(token, start_time, end_time):
    """Get blood pressure data (systolic/diastolic)"""
    # Blood pressure - systolic
    payload_systolic = {
        "aggregateBy": [{"dataTypeName": "com.google.blood_pressure.systolic"}],
        "bucketByTime": {"durationMillis": 86400000 * 7},
        "startTimeMillis": start_time,
        "endTimeMillis": end_time
    }

    # Blood pressure - diastolic
    payload_diastolic = {
        "aggregateBy": [{"dataTypeName": "com.google.blood_pressure.diastolic"}],
        "bucketByTime": {"durationMillis": 86400000 * 7},
        "startTimeMillis": start_time,
        "endTimeMillis": end_time
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

    # Get systolic
    response = requests.post(DATA_SOURCE_URL, headers=headers, json=payload_systolic)
    systolic = 0
    if response.status_code == 200:
        data = response.json()
        for bucket in data.get("bucket", []):
            for dataset in bucket.get("dataset", []):
                for point in dataset.get("point", []):
                    for value in point.get("value", []):
                        if "fpVal" in value:
                            systolic = round(value.get("fpVal", 0))
                            break

    # Get diastolic
    response = requests.post(DATA_SOURCE_URL, headers=headers, json=payload_diastolic)
    diastolic = 0
    if response.status_code == 200:
        data = response.json()
        for bucket in data.get("bucket", []):
            for dataset in bucket.get("dataset", []):
                for point in dataset.get("point", []):
                    for value in point.get("value", []):
                        if "fpVal" in value:
                            diastolic = round(value.get("fpVal", 0))
                            break

    if systolic == 0 or diastolic == 0:
        return "Not available"

    return f"{systolic}/{diastolic} mmHg"

def get_oxygen_saturation(token, start_time, end_time):
    """Get blood oxygen saturation data"""
    payload = {
        "aggregateBy": [{"dataTypeName": "com.google.oxygen_saturation"}],
        "bucketByTime": {"durationMillis": 86400000 * 7},
        "startTimeMillis": start_time,
        "endTimeMillis": end_time
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

    response = requests.post(DATA_SOURCE_URL, headers=headers, json=payload)

    if response.status_code != 200:
        return "Not available"

    data = response.json()
    total = 0
    count = 0

    for bucket in data.get("bucket", []):
        for dataset in bucket.get("dataset", []):
            for point in dataset.get("point", []):
                for value in point.get("value", []):
                    if "fpVal" in value:
                        total += value.get("fpVal", 0) * 100  # Convert to percentage
                        count += 1

    if count == 0:
        return "Not available"

    avg_spo2 = round(total / count)
    return f"{avg_spo2}%"

def get_blood_glucose(token, start_time, end_time):
    """Get blood glucose data"""
    payload = {
        "aggregateBy": [{"dataTypeName": "com.google.blood_glucose"}],
        "bucketByTime": {"durationMillis": 86400000 * 7},
        "startTimeMillis": start_time,
        "endTimeMillis": end_time
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

    response = requests.post(DATA_SOURCE_URL, headers=headers, json=payload)

    if response.status_code != 200:
        return "Not available"

    data = response.json()
    total = 0
    count = 0

    for bucket in data.get("bucket", []):
        for dataset in bucket.get("dataset", []):
            for point in dataset.get("point", []):
                for value in point.get("value", []):
                    if "fpVal" in value:
                        total += value.get("fpVal", 0)
                        count += 1

    if count == 0:
        return "Not available"

    avg_glucose = round(total / count, 1)
    return f"{avg_glucose} mg/dL"

def get_activity_segments(token, start_time, end_time):
    """Get activity segments (walking, running, cycling, etc.)"""
    payload = {
        "aggregateBy": [{"dataTypeName": "com.google.activity.segment"}],
        "bucketByTime": {"durationMillis": 86400000 * 7},
        "startTimeMillis": start_time,
        "endTimeMillis": end_time
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

    response = requests.post(DATA_SOURCE_URL, headers=headers, json=payload)

    if response.status_code != 200:
        return []

    data = response.json()
    activities = {}

    # Activity type mapping
    activity_map = {
        7: "Walking",
        8: "Running",
        1: "Biking",
        9: "In vehicle",
        3: "Still (not moving)",
        4: "Unknown",
        # Add more mappings as needed
    }

    for bucket in data.get("bucket", []):
        for dataset in bucket.get("dataset", []):
            for point in dataset.get("point", []):
                # Convert string to int if needed before division for start and end times
                start_time_nanos = point.get("startTimeNanos", 0)
                end_time_nanos = point.get("endTimeNanos", 0)

                if isinstance(start_time_nanos, str):
                    start_time_nanos = int(start_time_nanos)
                if isinstance(end_time_nanos, str):
                    end_time_nanos = int(end_time_nanos)

                for value in point.get("value", []):
                    if "intVal" in value:
                        activity_type = value.get("intVal", 0)
                        activity_name = activity_map.get(activity_type, f"Activity {activity_type}")

                        # Calculate duration in minutes
                        duration_mins = (end_time_nanos - start_time_nanos) / (60 * 1000000000)

                        if activity_name in activities:
                            activities[activity_name] += duration_mins
                        else:
                            activities[activity_name] = duration_mins

    # Convert to list of dictionaries for template rendering
    activity_list = []
    for name, minutes in activities.items():
        if minutes >= 1:  # Only include activities that lasted at least a minute
            activity_list.append({
                "name": name,
                "minutes": round(minutes),
                "hours": round(minutes / 60, 1)
            })

    # Sort by duration (descending)
    activity_list.sort(key=lambda x: x["minutes"], reverse=True)

    return activity_list


@app.route('/api/goals', methods=['POST'])
def update_goals():
    """Update user goals."""
    data = request.json
    username = 'guest'
    user = User.query.filter_by(username=username).first()
    user.goals = {
        "stepsGoal": data.get('stepsGoal', user.goals['stepsGoal']),
        "caloriesGoal": data.get('caloriesGoal', user.goals['caloriesGoal'])
    }
    db.session.commit()
    return jsonify({"message": "Goals updated successfully!", "goals": user.goals})

def format_duration(duration):
    """Format timedelta to readable string"""
    hours = duration.total_seconds() // 3600
    minutes = (duration.total_seconds() % 3600) // 60
    return f"{int(hours)}h {int(minutes)}m"

@app.route('/attendance')
def attendance():
    return render_template('attendance.html')

def mark_attendance_internal(username):
    current_time = datetime.now()
    current_date = current_time.date()
    
    # Check if already marked today
    existing = Attendance.query.filter_by(username=username, date=current_date).first()
    if existing:
        return existing.session_id

    login_time = current_time.time()
    new_record = Attendance(
        username=username,
        date=current_date,
        login_time=login_time,
        session_id=f"{username}_{current_time.strftime('%Y%m%d%H%M%S')}"
    )
    db.session.add(new_record)
    db.session.commit()
    return new_record.session_id

@app.route('/mark_attendance', methods=['POST'])
def mark_attendance():
    session_id = mark_attendance_internal('guest')
    return jsonify({'message': "Attendance marked successfully!", 'session_id': session_id})

@app.route('/mark_logout', methods=['POST'])
def mark_logout():
    data = request.get_json()
    session_id = data.get('session_id')

    if not session_id:
        return jsonify({'error': 'Session ID required'}), 400

    current_time = datetime.now()
    attendance_record = Attendance.query.filter_by(session_id=session_id).first()

    if attendance_record:
        login_datetime = datetime.combine(attendance_record.date, attendance_record.login_time)
        duration = current_time - login_datetime
        logout_time = current_time.time()

        attendance_record.logout_time = logout_time
        attendance_record.duration = format_duration(duration)
        db.session.commit()
        return jsonify({'message': 'Logout marked successfully!'})

    return jsonify({'error': 'No login record found for this session'}), 404

@app.route('/get_attendance', methods=['GET'])
def get_attendance():
    username = 'guest'
    month = request.args.get('month', datetime.now().month)
    year = request.args.get('year', datetime.now().year)

    attendance_records = Attendance.query.filter_by(username=username).filter(
        db.extract('month', Attendance.date) == int(month),
        db.extract('year', Attendance.date) == int(year)
    ).order_by(Attendance.date.desc(), Attendance.login_time.desc()).all()

    attendance_by_date = {}
    for record in attendance_records:
        date_str = record.date.strftime('%Y-%m-%d')
        if date_str not in attendance_by_date:
            attendance_by_date[date_str] = []

        attendance_by_date[date_str].append({
            'login_time': record.login_time.strftime('%H:%M:%S'),
            'logout_time': record.logout_time.strftime('%H:%M:%S') if record.logout_time else 'Not logged out',
            'duration': record.duration if record.duration else 'In progress',
            'session_id': record.session_id
        })

    cal = calendar.monthcalendar(int(year), int(month))

    return jsonify({
        'attendance': attendance_by_date,
        'calendar': cal,
        'month': month,
        'year': year
    })

@app.route('/scheduling')
def scheduling():
    # Check if there is an existing schedule
    if not current_schedule:
        flash("No schedule data available. Please create a schedule first.")
    return render_template('scheduling.html')

@app.route('/clear_schedule', methods=['POST'])
def clear_schedule():
    try:
        global current_schedule
        current_schedule.clear()
        return jsonify({"message": "Schedule cleared successfully"})
    except Exception as e:
        app.logger.error(f"Error clearing schedule: {str(e)}")
        return jsonify({"error": "Error clearing schedule"}), 500

@app.route('/chat', methods=['POST'])
def chat():
    try:
        user_input = request.json.get('user_input')
        update_mode = request.json.get('update_mode', False)

        if not user_input:
            return jsonify({"error": "Empty input"}), 400

        if user_input.lower() in ["exit", "quit", "stop"]:
            return jsonify({"response": "Gym Instructor: Goodbye! Stay healthy!"})

        if update_mode:
            user_input = f"Please update the schedule with these changes: {user_input}"

        messages.append({"role": "user", "content": user_input})

        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.7,
            max_tokens=1024,
            top_p=1,
            stream=True,
            stop=None,
        )

        response = ""
        for chunk in completion:
            content = chunk.choices[0].delta.content or ""
            response += content

        messages.append({"role": "assistant", "content": response})

        # Save the conversation to the database
        user = User.query.filter_by(username='guest').first()
        new_conversation = Conversation(
            user_id=user.id,
            user_message=user_input,
            bot_response=response
        )
        db.session.add(new_conversation)
        db.session.commit()

        schedule_data = parse_detailed_schedule(response)

        return jsonify({
            "response": response,
            "parsed_schedule": schedule_data
        })
    except Exception as e:
        app.logger.error(f"Error in chat endpoint: {str(e)}")
        return jsonify({"error": "Internal server error"}), 500

def parse_detailed_schedule(response):
    schedule_data = {}

    day_sections = re.split(r'(\w+day):', response)

    for i in range(1, len(day_sections), 2):
        if i + 1 >= len(day_sections):
            break

        day = day_sections[i].strip()
        content = day_sections[i + 1].strip()

        time_match = re.search(r'Time:\s*([\d:]+\s*(?:AM|PM))', content)
        time = time_match.group(1) if time_match else ""

        warmup_match = re.search(r'Warm-up:\s*([^:]+?)(?=Main Exercises:|$)', content)
        warmup = warmup_match.group(1).strip() if warmup_match else ""

        exercises_match = re.search(r'Main Exercises:(.*?)(?=Cool-down:|$)', content, re.DOTALL)
        exercises = exercises_match.group(1).strip() if exercises_match else ""

        cooldown_match = re.search(r'Cool-down:\s*([^:]+?)(?=Total Duration:|$)', content)
        cooldown = cooldown_match.group(1).strip() if cooldown_match else ""

        duration_match = re.search(r'Total Duration:\s*(\d+\s*minutes)', content)
        duration = duration_match.group(1) if duration_match else ""

        intensity_match = re.search(r'Intensity:\s*([^:]+?)(?=\n|$)', content)
        intensity = intensity_match.group(1).strip() if intensity_match else ""

        schedule_data[day] = {
            'time': time,
            'warmup': warmup,
            'exercises': exercises,
            'cooldown': cooldown,
            'duration': duration,
            'intensity': intensity
        }

    return schedule_data

@app.route('/finalize_schedule', methods=['POST'])
def finalize_schedule():
    try:
        global current_schedule
        schedule_data = request.json.get('schedule')
        update_mode = request.json.get('update_mode', False)

        if not schedule_data:
            return jsonify({"error": "No schedule data provided"}), 400

        if update_mode:
            current_schedule.update(schedule_data)
        else:
            current_schedule.clear()
            current_schedule.update(schedule_data)

        return jsonify({
            "message": "Schedule updated successfully!",
            "schedule": current_schedule
        })
    except Exception as e:
        app.logger.error(f"Error in finalize_schedule: {str(e)}")
        return jsonify({"error": "Error finalizing schedule"}), 500

@app.route('/download_schedule', methods=['GET'])
def download_schedule():
    try:
        if not current_schedule:
            return jsonify({"error": "No schedule has been finalized yet"}), 404

        output = io.BytesIO()

        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            workbook = writer.book

            header_format = workbook.add_format({
                'bold': True,
                'bg_color': '#C6EFCE',
                'border': 1,
                'align': 'center',
                'valign': 'vcenter',
                'text_wrap': True
            })

            cell_format = workbook.add_format({
                'text_wrap': True,
                'valign': 'top',
                'border': 1
            })

            detailed_data = []
            for day, details in current_schedule.items():
                detailed_data.append({
                    'Day': day,
                    'Time': details['time'],
                    'Warm-up': details['warmup'],
                    'Main Exercises': details['exercises'].replace('\n', ', '),
                    'Cool-down': details['cooldown'],
                    'Duration': details['duration'],
                    'Intensity': details['intensity']
                })

            df_detailed = pd.DataFrame(detailed_data)
            df_detailed.to_excel(writer, sheet_name='Workout Schedule', index=False)

            sheet = writer.sheets['Workout Schedule']

            column_widths = {
                'Day': 15,
                'Time': 15,
                'Warm-up': 30,
                'Main Exercises': 50,
                'Cool-down': 30,
                'Duration': 15,
                'Intensity': 15
            }

            for idx, (col, width) in enumerate(column_widths.items()):
                sheet.set_column(idx, idx, width)
                sheet.write(0, idx, col, header_format)

            for row in range(1, len(detailed_data) + 1):
                for col in range(len(df_detailed.columns)):
                    sheet.write(row, col, df_detailed.iloc[row-1, col], cell_format)

        output.seek(0)
        filename = f'gym_schedule_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'

        return send_file(
            output,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name=filename
        )

    except Exception as e:
        app.logger.error(f"Error in download_schedule: {str(e)}")
        return jsonify({"error": f"Error downloading schedule: {str(e)}"}), 500

@app.route('/conversations', methods=['GET'])
def get_conversations():
    user = User.query.filter_by(username='guest').first()
    user_id = user.id
    conversations = Conversation.query.filter_by(user_id=user_id).order_by(Conversation.timestamp.desc()).all()

    conversation_list = []
    for conversation in conversations:
        conversation_list.append({
            'timestamp': conversation.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'user_message': conversation.user_message,
            'bot_response': conversation.bot_response
        })

    return jsonify(conversation_list)

if __name__ == '__main__':
    app.run(debug=True, threaded=True, port=5000)