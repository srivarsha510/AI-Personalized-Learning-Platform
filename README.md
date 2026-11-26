# LearnWise — AI-Based Personalized Learning Platform

A Flask-based learning platform with student registration/login, quizzes, saved quiz history,
performance dashboards, learning profiles, rule-based study guidance, and an optional trained
machine-learning prediction endpoint.

## Included
- Flask application and responsive HTML/CSS templates
- SQLite database created automatically on first run
- Password hashing and session-based login
- Randomized subject quizzes and automatic scoring
- Student dashboard with quiz statistics and history
- Learning profile form
- Personalized study guidance based on quiz performance
- ML training script and `/predict` endpoint
- Render and Docker deployment configuration

## Run locally (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python app.py
```
Open http://127.0.0.1:5000

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## Create an account
1. Open the site.
2. Choose **Create account**.
3. Register with your name, email, and a password of at least 8 characters.
4. Log in and start a quiz.

## Train and enable the ML model
The trained model file is intentionally not fabricated or replaced with a dummy model.
Place the original project CSV at:
`data/AI_Personalized_Learning.csv`

The CSV must contain these feature columns:
`age, gender, education_level, learning_style, previous_gpa, completed_modules,
avg_time_per_module, engagement_score, distraction_events, quiz_accuracy,
feedback_score, contextual_difficulty_level, path_efficiency_score`

It must also contain the target column `learning_outcome` (e.g. Excellent, Good, Fair, Fail).

Then run:
```powershell
python train_model.py --data data/AI_Personalized_Learning.csv
```
This creates `models/student_model.pkl`. Restart the app after training. The `/predict`
endpoint then uses the saved sklearn pipeline. Without the trained model, the rest of the
website works; `/predict` returns HTTP 503 with setup instructions.

**Important:** the CSV file and the model artifact were not available in the files that could
be exported into this package. Add your exact dataset and trained `student_model.pkl` before
claiming the deployed prediction endpoint is active. Do not upload private student data to a
public repository.

## Deploy on Render
1. Create a GitHub repository and upload this folder (do not upload `.env`, `students.db`,
   private student records, or API secrets).
2. In Render, choose **New > Blueprint** and connect the repository.
3. Render reads `render.yaml`, installs requirements, and starts Gunicorn.
4. Keep the persistent disk enabled; it stores SQLite data between deploys.
5. Open the generated Render URL and test registration, login, quiz submission, dashboard,
   and `/api/status`.

For larger production workloads, migrate SQLite to managed PostgreSQL and add CSRF protection,
rate limiting, email verification, backups, and centralized logging before public launch.

## Deploy with Docker
```bash
docker build -t learnwise .
docker run --rm -p 5000:5000 -e SECRET_KEY="replace-this" -v learnwise-data:/data \
  -e DATABASE_PATH=/data/students.db learnwise
```

## API
- `GET /api/status` — application health and model-file presence.
- `POST /predict` — authenticated JSON prediction. Supply all 13 model feature fields.

## Notes
This is a deployment-ready starter application, not a claim that a live public deployment
has already been created. Configure a strong `SECRET_KEY`, attach the original dataset,
train and verify the model, and complete the smoke tests before production use.
