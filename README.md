# AI-Powered Fitness Trainer

An advanced AI-powered fitness trainer that uses computer vision (MediaPipe) to track exercise posture, counts repetitions, and provides real-time feedback. It also integrates with Groq for personalized fitness scheduling and Google Fit for activity tracking.

## Features

- **Posture Correction**: Real-time feedback on exercise form using MediaPipe.
- **Exercise Tracking**: Automatically counts reps for Push-ups, Squats, Pull-ups, and Biceps Curls.
- **Plank Timer**: Tracks plank duration with form monitoring.
- **AI Fitness Assistant**: Personalized exercise schedules generated via Groq (LLM).
- **Google Fit Integration**: Syncs and displays fitness data from your Google account.
- **Web Dashboard**: Modern, interactive interface for tracking your fitness journey.

## Tech Stack

- **Backend**: Flask (Python)
- **Frontend**: HTML5, CSS3, JavaScript
- **Computer Vision**: OpenCV, MediaPipe
- **AI**: Groq API
- **Database**: SQLite (SQLAlchemy)
- **Deployment**: Docker, Gunicorn

## Getting Started

### Prerequisites

- Python 3.8+
- Webcam (for posture correction)
- Internet connection

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Sarim043/AI-Powered-Fitness-Trainer.git
   cd AI-Powered-Fitness-Trainer
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up Environment Variables**:
   Copy `.env.example` to `.env` and fill in your API keys:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and add your keys:
   - `GROQ_API_KEY`: Get from [Groq Console](https://console.groq.com/)
   - `GOOGLE_CLIENT_ID` & `GOOGLE_CLIENT_SECRET`: Get from [Google Cloud Console](https://console.cloud.google.com/)
   - `FLASK_SECRET_KEY`: A random string for session security

### Running the Application

**Option 1: Standard Python**
```bash
python app.py
```

**Option 2: Using the Batch file (Windows)**
Double-click `run_project.bat`

**Option 3: Using Docker**
```bash
docker-compose up --build
```

The application will be available at `http://127.0.0.1:5000/`.

## Usage

1. **Home**: Enter your details (Weight, Height, etc.) to personalize your profile.
2. **Posture Correction**: Select an exercise and use your camera to get real-time feedback.
3. **Scheduling**: Chat with the AI instructor to get a custom workout plan.
4. **Dashboard**: Connect with Google Fit to see your activity stats.

## License

MIT License
