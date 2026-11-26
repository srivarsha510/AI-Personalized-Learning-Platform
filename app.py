import os
import sqlite3
import json
import io
from pypdf import PdfReader
from functools import wraps
from pathlib import Path
import re
import joblib
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from ai_service import generate_ai_response

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = os.getenv("DATABASE_PATH", str(BASE_DIR / "students.db"))
MODEL_PATH = BASE_DIR / "models" / "student_model.pkl"

FEATURES = [
    "age", "gender", "education_level", "learning_style", "previous_gpa",
    "completed_modules", "avg_time_per_module", "engagement_score",
    "distraction_events", "quiz_accuracy", "feedback_score",
    "contextual_difficulty_level", "path_efficiency_score"
]

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "change-this-before-deployment")
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("COOKIE_SECURE", "false").lower() == "true",
    MAX_CONTENT_LENGTH=2 * 1024 * 1024,
)

def get_db():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con

def init_db():
    with get_db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS quiz_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            subject TEXT NOT NULL,
            score INTEGER NOT NULL,
            total INTEGER NOT NULL,
            percentage REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS learning_profiles (
            student_id INTEGER PRIMARY KEY,
            age INTEGER,
            gender TEXT,
            education_level TEXT,
            learning_style TEXT,
            previous_gpa REAL,
            completed_modules INTEGER DEFAULT 0,
            avg_time_per_module REAL DEFAULT 0,
            engagement_score REAL DEFAULT 0,
            distraction_events INTEGER DEFAULT 0,
            feedback_score REAL DEFAULT 0,
            contextual_difficulty_level TEXT DEFAULT 'Medium',
            path_efficiency_score REAL DEFAULT 0,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE
        )""")

        
        con.execute("""CREATE TABLE IF NOT EXISTS pdf_documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            filename TEXT NOT NULL,
            extracted_text TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE
        )""")


QUESTIONS = {
    "Python": [
        {"question":"Which keyword defines a function in Python?","options":["func","def","function","define"],"answer":"def","topic":"Functions"},
        {"question":"Which data type is immutable?","options":["list","dictionary","tuple","set"],"answer":"tuple","topic":"Data types"},
        {"question":"What does len([1, 2, 3]) return?","options":["2","3","4","1"],"answer":"3","topic":"Built-ins"},
        {"question":"Which symbol starts a comment in Python?","options":["//","#","/*","--"],"answer":"#","topic":"Syntax"},
        {"question":"What is the result of 2 ** 3?","options":["6","8","9","5"],"answer":"8","topic":"Operators"},
        {"question":"Which statement handles exceptions?","options":["catch","except","error","final"],"answer":"except","topic":"Exceptions"},
    ],
    "Machine Learning": [
        {"question":"Which algorithm is commonly used for classification?","options":["Linear Regression","Decision Tree","K-Means only","PCA"],"answer":"Decision Tree","topic":"Classification"},
        {"question":"What is overfitting?","options":["Model performs well on unseen data","Model memorizes training data","Data has no labels","Model is too simple"],"answer":"Model memorizes training data","topic":"Model evaluation"},
        {"question":"Which metric is the harmonic mean of precision and recall?","options":["Accuracy","F1-score","MAE","R-squared"],"answer":"F1-score","topic":"Evaluation"},
        {"question":"K-Means is primarily a...","options":["Clustering algorithm","Regression algorithm","Sorting algorithm","Neural network"],"answer":"Clustering algorithm","topic":"Clustering"},
        {"question":"What is a feature in a dataset?","options":["An input variable","The final report","A model error","A database key only"],"answer":"An input variable","topic":"Data"},
        {"question":"Why split data into train and test sets?","options":["To increase rows","To estimate generalization","To remove labels","To sort data"],"answer":"To estimate generalization","topic":"Evaluation"},
    ],
    "Database": [
        {"question":"Which SQL command retrieves rows?","options":["GET","SELECT","FETCH ALL","OPEN"],"answer":"SELECT","topic":"SQL"},
        {"question":"Which key uniquely identifies a row?","options":["Foreign key","Primary key","Candidate value","Index only"],"answer":"Primary key","topic":"Database design"},
        {"question":"What does JOIN do?","options":["Combines related rows","Deletes a table","Creates a database","Encrypts a column"],"answer":"Combines related rows","topic":"SQL"},
        {"question":"Which command modifies existing rows?","options":["CHANGE","UPDATE","ALTER ROW","MODIFY"],"answer":"UPDATE","topic":"SQL"},
        {"question":"What does ACID describe?","options":["Database transaction properties","A query language","A data type","A network protocol"],"answer":"Database transaction properties","topic":"Transactions"},
        {"question":"Which clause filters grouped results?","options":["WHERE","ORDER BY","HAVING","LIMIT"],"answer":"HAVING","topic":"SQL"},
    ],
    "Data Structures": [
        {"question":"Which structure follows LIFO?","options":["Queue","Stack","Tree","Graph"],"answer":"Stack","topic":"Stacks and queues"},
        {"question":"Which structure follows FIFO?","options":["Stack","Queue","Heap","Set"],"answer":"Queue","topic":"Stacks and queues"},
        {"question":"Average lookup time in a hash table is typically...","options":["O(1)","O(n)","O(n log n)","O(n²)"],"answer":"O(1)","topic":"Hashing"},
        {"question":"Which traversal visits left, root, right in a binary tree?","options":["Preorder","Inorder","Postorder","Level order"],"answer":"Inorder","topic":"Trees"},
        {"question":"Binary search requires data to be...","options":["Random","Sorted","Unique only","Reversed"],"answer":"Sorted","topic":"Searching"},
        {"question":"Which graph traversal uses a queue?","options":["DFS","BFS","Inorder","Binary search"],"answer":"BFS","topic":"Graphs"},
    ]
}

def login_required(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if "student_id" not in session:
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapped

def load_model():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            app.logger.exception("Could not load the saved ML model")
    return None

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        # Name validation
        if not re.fullmatch(r"[A-Za-z ]{2,50}", name):
            flash("Name must contain only letters and spaces (2-50 characters).", "error")
            return render_template("register.html")

        # Email validation
        email_pattern = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"

        if not re.fullmatch(email_pattern, email):
            flash("Please enter a valid email address.", "error")
            return render_template("register.html")

        # Password validation
        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "error")
            return render_template("register.html")

        try:
            with get_db() as con:
                con.execute(
                    "INSERT INTO students(name,email,password_hash) VALUES(?,?,?)",
                    (name, email, generate_password_hash(password))
                )

            flash("Account created successfully. Please log in.", "success")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("An account with this email already exists.", "error")

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        with get_db() as con:
            user = con.execute("SELECT * FROM students WHERE email=?", (email,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["student_id"] = user["id"]
            session["student_name"] = user["name"]
            return redirect(url_for("dashboard"))
        flash("Incorrect email or password.", "error")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))

@app.route("/dashboard")
@login_required
def dashboard():
    sid = session["student_id"]
    with get_db() as con:
        stats = con.execute("""SELECT COUNT(*) total_quizzes,
            COALESCE(ROUND(AVG(percentage),1),0) average_score,
            COALESCE(MAX(percentage),0) best_score
            FROM quiz_results WHERE student_id=?""", (sid,)).fetchone()
        subjects = con.execute("""SELECT subject, COUNT(*) attempts,
            ROUND(AVG(percentage),1) average_score FROM quiz_results
            WHERE student_id=? GROUP BY subject ORDER BY subject""", (sid,)).fetchall()
        history = con.execute("""SELECT subject,score,total,percentage,created_at
            FROM quiz_results WHERE student_id=? ORDER BY id DESC LIMIT 10""", (sid,)).fetchall()
        profile = con.execute("SELECT * FROM learning_profiles WHERE student_id=?", (sid,)).fetchone()
    recommendation = get_recommendation(subjects, stats["average_score"])
    try:
        course_recommendations = get_course_recommendations(
            profile, subjects, stats
        )
    except Exception:
        app.logger.exception("Dashboard course recommendations failed")
        course_recommendations = (
            "Course recommendations are temporarily unavailable. "
            "Please try again later."
        )
    return render_template("dashboard.html", student_name=session["student_name"],
                           stats=stats, subjects=subjects, history=history,
                           recommendation=recommendation,
                           course_recommendations=course_recommendations,
                           profile=profile)
def get_recommendation(subjects, average):
    if not subjects:
        return {"title":"Start with a short assessment", "detail":"Complete a quiz so the platform can understand your current level."}
    weakest = min(subjects, key=lambda x: x["average_score"])
    if weakest["average_score"] < 50:
        return {"title":f"Strengthen {weakest['subject']}", "detail":"Review the fundamentals, then retry a beginner-level quiz. Your recent results show this is the area needing the most practice."}
    if average >= 80:
        return {"title":"Ready for a challenge", "detail":f"Your average is {average:.1f}%. Try advanced exercises and apply your knowledge in a small project."}
    return {"title":f"Keep practising {weakest['subject']}", "detail":"Your performance is progressing. Review missed concepts and take another quiz to reinforce them."}

def get_course_recommendations(profile, subjects, stats):
    if not profile:
        return "Complete your learning profile to receive personalized course recommendations."

    subject_performance = [
        {
            "subject": row["subject"],
            "attempts": row["attempts"],
            "average_score": row["average_score"]
        }
        for row in subjects
    ]

    profile_data = dict(profile)

    prompt = f"""
You are LearnWise, an expert AI learning advisor.

Recommend exactly 5 online courses for this student.

STUDENT LEARNING PROFILE:
{profile_data}

QUIZ PERFORMANCE:
{subject_performance}

TOTAL QUIZZES: {stats['total_quizzes']}
OVERALL AVERAGE: {stats['average_score']}%

RECOMMENDATION RULES:

1. Recommend courses from DIFFERENT relevant subjects.
2. Do not recommend five courses from the same subject.
3. Include:
   - One course to improve the student's weakest subject.
   - Two courses to develop new technical skills.
   - One course related to AI/ML or the student's specialization.
   - One practical project-based course.
4. Consider the student's education level and learning style.
5. Use quiz performance to identify strengths and weaknesses.
6. Include resources from YouTube, Coursera, edX and freeCodeCamp.
7. Prefer free courses.
8. Include a reliable clickable course URL when known.
9. Never invent course URLs.

FORMAT:

# Recommended Courses

For each course include:
- Course title
- Platform
- Difficulty
- Why it is recommended
- Course URL

Keep every course separate and avoid repeating the same subject.
"""
    return generate_ai_response(
        prompt=prompt,
        system_prompt=(
            "You are an expert educational advisor. "
            "Provide practical, personalized and relevant "
            "online learning recommendations."
        )
    )

@app.route("/assessment")
@login_required
def assessment():
    return render_template("assessment.html", subjects=sorted(QUESTIONS.keys()))

@app.route("/quiz/<subject>", methods=["GET", "POST"])
@login_required
def quiz(subject):
    if subject not in QUESTIONS:
        flash("Subject not found.", "error")
        return redirect(url_for("assessment"))
    if request.method == "GET":
        import random
        selected = random.sample(QUESTIONS[subject], k=min(5, len(QUESTIONS[subject])))
        session["active_quiz"] = {"subject": subject, "questions": selected}
        return render_template("quiz.html", subject=subject, questions=selected)
    active = session.get("active_quiz")
    if not active or active.get("subject") != subject:
        flash("Quiz session expired. Please start again.", "error")
        return redirect(url_for("assessment"))
    questions = active["questions"]
    score = sum(1 for i, q in enumerate(questions) if request.form.get(f"q{i}") == q["answer"])
    total = len(questions)
    percentage = round(score / total * 100, 1) if total else 0
    with get_db() as con:
        con.execute("""INSERT INTO quiz_results(student_id,subject,score,total,percentage)
                       VALUES(?,?,?,?,?)""", (session["student_id"], subject, score, total, percentage))
    session.pop("active_quiz", None)
    return render_template("quiz_result.html", subject=subject, score=score, total=total, percentage=percentage)


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    sid = session["student_id"]

    if request.method == "POST":
        try:
            values = (
                int(request.form.get("age") or 0),
                request.form.get("gender", "Prefer not to say"),
                request.form.get("education_level", "Undergraduate"),
                request.form.get("learning_style", "Visual"),
                float(request.form.get("previous_gpa") or 0),
                int(request.form.get("completed_modules") or 0),
                float(request.form.get("avg_time_per_module") or 0),
                float(request.form.get("engagement_score") or 0),
                int(request.form.get("distraction_events") or 0),
                float(request.form.get("feedback_score") or 0),
                request.form.get("contextual_difficulty_level", "Medium"),
                float(request.form.get("path_efficiency_score") or 0),
                sid
            )

            with get_db() as con:
                con.execute("""INSERT INTO learning_profiles
                (age,gender,education_level,learning_style,previous_gpa,
                completed_modules,avg_time_per_module,engagement_score,
                distraction_events,feedback_score,contextual_difficulty_level,
                path_efficiency_score,student_id)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(student_id) DO UPDATE SET
                age=excluded.age,
                gender=excluded.gender,
                education_level=excluded.education_level,
                learning_style=excluded.learning_style,
                previous_gpa=excluded.previous_gpa,
                completed_modules=excluded.completed_modules,
                avg_time_per_module=excluded.avg_time_per_module,
                engagement_score=excluded.engagement_score,
                distraction_events=excluded.distraction_events,
                feedback_score=excluded.feedback_score,
                contextual_difficulty_level=excluded.contextual_difficulty_level,
                path_efficiency_score=excluded.path_efficiency_score,
                updated_at=CURRENT_TIMESTAMP""", values)

                profile_data = con.execute(
                    "SELECT * FROM learning_profiles WHERE student_id=?",
                    (sid,)
                ).fetchone()

                quiz_data = con.execute("""
                    SELECT AVG(percentage) AS quiz_accuracy
                    FROM quiz_results
                    WHERE student_id=?
                """, (sid,)).fetchone()

            quiz_accuracy = quiz_data["quiz_accuracy"]

            model = load_model()

            if model is not None:
                model_input = {
                    "age": profile_data["age"],
                    "gender": profile_data["gender"],
                    "education_level": profile_data["education_level"],
                    "learning_style": profile_data["learning_style"],
                    "previous_gpa": profile_data["previous_gpa"],
                    "completed_modules": profile_data["completed_modules"],
                    "avg_time_per_module": profile_data["avg_time_per_module"],
                    "engagement_score": profile_data["engagement_score"],
                    "distraction_events": profile_data["distraction_events"],
                    "quiz_accuracy": quiz_accuracy,
                    "feedback_score": profile_data["feedback_score"],
                    "contextual_difficulty_level": profile_data["contextual_difficulty_level"],
                    "path_efficiency_score": profile_data["path_efficiency_score"]
                }

                input_df = pd.DataFrame(
                    [model_input],
                    columns=FEATURES
                )

                prediction = model.predict(input_df)[0]

                flash(
                    f"Profile saved! Your predicted learning outcome: {prediction}",
                    "success"
                )
            else:
                flash(
                    "Profile saved, but the trained ML model is unavailable.",
                    "error"
                )

            return redirect(url_for("dashboard"))

        except (ValueError, sqlite3.Error):
            app.logger.exception("Profile saving failed")
            flash("Please check the profile values and try again.", "error")

        except Exception:
            app.logger.exception("ML prediction failed")
            flash(
                "Profile saved, but ML prediction could not be completed.",
                "error"
            )

    with get_db() as con:
        profile_data = con.execute(
            "SELECT * FROM learning_profiles WHERE student_id=?",
            (sid,)
        ).fetchone()

    return render_template("profile.html", profile=profile_data)

@app.route("/predict", methods=["POST"])
@login_required
def predict():
    data = request.get_json(silent=True) or {}
    missing = [field for field in FEATURES if field not in data]
    if missing:
        return jsonify({"error":"Missing model features", "fields":missing}), 400
    model = load_model()
    if model is None:
        return jsonify({"error":"Trained model not found. Run python train_model.py after placing the project CSV at data/AI_Personalized_Learning.csv."}), 503
    try:
        row = pd.DataFrame([{field:data[field] for field in FEATURES}], columns=FEATURES)
        result = model.predict(row)[0]
        return jsonify({"status":"success", "prediction":str(result)})
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error":str(exc)}), 400

@app.get("/api/status")
def api_status():
    return jsonify({"status":"ok", "application":"LearnWise", "model_loaded":MODEL_PATH.exists()})


@app.route("/ai-tutor")
@login_required
def ai_tutor():
    return render_template("ai_tutor.html")


@app.route("/ai-tutor/chat", methods=["POST"])
@login_required
def ai_tutor_chat():
    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()

    if not message:
        return jsonify({"error": "Please enter a question."}), 400

    if len(message) > 2000:
        return jsonify({"error": "Your question is too long. Maximum 2000 characters."}), 400

    try:
        reply = generate_ai_response(
            prompt=message,
            system_prompt=(
                "You are LearnWise AI Tutor, a friendly and patient "
                "personal learning assistant. Explain concepts clearly "
                "with simple examples suitable for students."
            )
        )

        return jsonify({"reply": reply})

    except Exception:
        app.logger.exception("AI Tutor request failed")
        return jsonify({
            "error": "The AI Tutor is temporarily unavailable. Please try again."
        }), 503


@app.route("/learning-path")
@login_required
def learning_path():
    return render_template("learning_path.html")



@app.route("/learning-path/generate", methods=["POST"])
@login_required
def generate_learning_path():
    data = request.get_json(silent=True) or {}

    subject = data.get("subject", "").strip()
    level = data.get("level", "").strip()
    goal = data.get("goal", "").strip()

    if not subject or not level or not goal:
        return jsonify({"error": "Please fill in all the fields."}), 400

    if len(subject) > 100 or len(goal) > 1000:
        return jsonify({"error": "Please shorten your input and try again."}), 400

    try:
        sid = session["student_id"]

        # Retrieve the student's saved learning profile
        with get_db() as con:
            profile_data = con.execute(
                "SELECT * FROM learning_profiles WHERE student_id=?",
                (sid,)
            ).fetchone()

            quiz_data = con.execute(
                "SELECT AVG(percentage) AS quiz_accuracy "
                "FROM quiz_results WHERE student_id=?",
                (sid,)
            ).fetchone()

        if not profile_data:
            return jsonify({
                "error": "Please save your learning profile before generating a personalized path."
            }), 400

        quiz_accuracy = quiz_data["quiz_accuracy"] or 0

        # Predict the learning outcome using the trained ML model
        model = load_model()

        if model is None:
            return jsonify({
                "error": "The trained ML model is unavailable."
            }), 503

        model_input = {
            "age": profile_data["age"],
            "gender": profile_data["gender"],
            "education_level": profile_data["education_level"],
            "learning_style": profile_data["learning_style"],
            "previous_gpa": profile_data["previous_gpa"],
            "completed_modules": profile_data["completed_modules"],
            "avg_time_per_module": profile_data["avg_time_per_module"],
            "engagement_score": profile_data["engagement_score"],
            "distraction_events": profile_data["distraction_events"],
            "quiz_accuracy": quiz_accuracy,
            "feedback_score": profile_data["feedback_score"],
            "contextual_difficulty_level": profile_data["contextual_difficulty_level"],
            "path_efficiency_score": profile_data["path_efficiency_score"]
        }

        input_df = pd.DataFrame([model_input], columns=FEATURES)
        prediction = str(model.predict(input_df)[0])

        # Generate an ML-personalized learning roadmap using AI
        learning_path_result = generate_ai_response(
            prompt=(
                f"Create a personalized learning roadmap for this student:\n"
                f"Subject: {subject}\n"
                f"Current Level: {level}\n"
                f"Learning Goal: {goal}\n"
                f"ML Predicted Learning Outcome: {prediction}\n"
                f"Quiz Accuracy: {quiz_accuracy:.2f}%\n"
                f"Learning Style: {profile_data['learning_style']}\n\n"
                "Adapt the roadmap to the predicted learning outcome:\n"
                "- Excellent: advanced topics and challenging projects.\n"
                "- Good: intermediate topics and practical exercises.\n"
                "- Fair: additional practice and concept reinforcement.\n"
                "- Fail: foundational concepts and step-by-step guidance.\n\n"
                "Include:\n"
                "1. Learning objectives\n"
                "2. Topics in the correct learning order\n"
                "3. Practical exercises and projects\n"
                "4. Weekly study plan\n"
                "5. Final assessment and revision tips\n"
                "6. Recommended courses and learning resources from "
                "YouTube, Coursera, edX, freeCodeCamp and other relevant websites.\n"
                "For each resource, provide its title, platform and a reliable "
                "URL. If an exact course URL is uncertain, provide a search link "
                "instead of inventing a link.\n"
                "Use simple language and clear headings."
            ),
            system_prompt=(
                "You are LearnWise AI, an expert personalized learning planner. "
                "Use the student's ML-predicted outcome and saved profile to "
                "adapt the roadmap. Give supportive, practical recommendations. "
                "Do not claim that the ML prediction is guaranteed."
            )
        )

        return jsonify({
            "learning_path": learning_path_result,
            "predicted_outcome": prediction
        })

    except Exception:
        app.logger.exception("Learning Path generation failed")
        return jsonify({
            "error": "Unable to generate your personalized learning path right now. Please try again."
        }), 503



@app.route("/pdf-learning")
@login_required
def pdf_learning():
    return render_template("pdf_learning.html")


@app.route("/pdf-learning/upload", methods=["POST"])
@login_required
def upload_pdf():
    if "pdf_file" not in request.files:
        return jsonify({"error": "Please select a PDF file."}), 400

    pdf_file = request.files["pdf_file"]

    if not pdf_file.filename:
        return jsonify({"error": "No file selected."}), 400

    if not pdf_file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are allowed."}), 400

    try:
        pdf_bytes = pdf_file.read()

        if not pdf_bytes.startswith(b"%PDF-"):
            return jsonify({"error": "The uploaded file is not a valid PDF."}), 400

        reader = PdfReader(io.BytesIO(pdf_bytes))

        if reader.is_encrypted:
            return jsonify({"error": "Password-protected PDFs are not supported."}), 400

        if len(reader.pages) > 100:
            return jsonify({"error": "PDF cannot contain more than 100 pages."}), 400

        extracted_text = "\n".join(
            page.extract_text() or "" for page in reader.pages
        ).strip()

        if not extracted_text:
            return jsonify({
                "error": "No readable text found. Please upload a text-based PDF."
            }), 400

        if len(extracted_text) > 30000:
            extracted_text = extracted_text[:30000]

        filename = os.path.basename(pdf_file.filename)

        with get_db() as con:
            con.execute(
                """INSERT INTO pdf_documents
                   (student_id, filename, extracted_text)
                   VALUES (?, ?, ?)""",
                (session["student_id"], filename, extracted_text)
            )

        summary = generate_ai_response(
            prompt=(
                "Create a clear study summary of this PDF. "
                "Use headings, important points and simple explanations.\n\n"
                + extracted_text[:12000]
            ),
            system_prompt=(
                "You are LearnWise AI. Summarize only the information "
                "provided in the uploaded document. Do not invent facts."
            )
        )

        return jsonify({"summary": summary})

    except Exception:
        app.logger.exception("PDF upload or summary generation failed")
        return jsonify({
            "error": "Unable to process this PDF. Please try another file."
        }), 500

@app.route("/pdf-learning/ask", methods=["POST"])
@login_required
def ask_pdf_question():
    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    if len(question) > 2000:
        return jsonify({"error": "Question is too long."}), 400

    try:
        with get_db() as con:
            document = con.execute(
                """SELECT filename, extracted_text
                   FROM pdf_documents
                   WHERE student_id = ?
                   ORDER BY id DESC
                   LIMIT 1""",
                (session["student_id"],)
            ).fetchone()

        if not document:
            return jsonify({
                "error": "Please upload a PDF first."
            }), 404

        answer = generate_ai_response(
            prompt=(
                f"Uploaded document: {document['filename']}\n\n"
                f"Document content:\n"
                f"{document['extracted_text'][:12000]}\n\n"
                f"Student question: {question}"
            ),
            system_prompt=(
                "You are LearnWise AI. Answer using only the uploaded "
                "PDF content. If the answer is not in the document, "
                "clearly say so. Explain in simple language."
            )
        )

        return jsonify({"answer": answer})

    except Exception:
        app.logger.exception("PDF question-answer request failed")
        return jsonify({
            "error": "Unable to answer right now. Please try again."
        }), 503

@app.route("/ai-quiz")
@login_required
def ai_quiz():
    return render_template("ai_quiz.html")
@app.route("/ai-quiz/generate", methods=["POST"])
@login_required
def generate_ai_quiz():
    data = request.get_json(silent=True) or {}

    subject = data.get("subject", "").strip()
    topic = data.get("topic", "").strip()
    difficulty = data.get("difficulty", "").strip()

    if not subject or not topic or not difficulty:
        return jsonify({"error": "Please fill in all quiz details."}), 400

    if len(subject) > 100 or len(topic) > 200:
        return jsonify({"error": "Subject or topic is too long."}), 400

    if difficulty not in ["Beginner", "Intermediate", "Advanced"]:
        return jsonify({"error": "Invalid difficulty level."}), 400

    try:
        ai_response = generate_ai_response(
            prompt=f"""
Create exactly 5 multiple-choice quiz questions.

Subject: {subject}
Topic: {topic}
Difficulty: {difficulty}

Return ONLY valid JSON in this exact structure:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "correct_answer": 0,
      "explanation": "Simple explanation"
    }}
  ]
}}

Rules:
- Each question must have exactly 4 options.
- correct_answer must be an integer from 0 to 3.
- Make questions educational and appropriate for the difficulty.
- Do not include Markdown or text outside the JSON.
""",
            system_prompt=(
                "You are LearnWise AI, an expert quiz creator. "
                "Generate accurate educational multiple-choice questions."
            )
        )

        quiz_data = json.loads(ai_response)

        questions = quiz_data.get("questions", [])

        if len(questions) != 5:
            raise ValueError("AI did not generate exactly 5 questions.")

        for question in questions:
            if (
                not isinstance(question, dict)
                or not isinstance(question.get("question"), str)
                or not isinstance(question.get("options"), list)
                or len(question["options"]) != 4
                or not all(isinstance(option, str) for option in question["options"])
                or type(question.get("correct_answer")) is not int
                or question["correct_answer"] not in range(4)
                or not isinstance(question.get("explanation"), str)
            ):
                raise ValueError("Invalid quiz question format.")

        session["ai_quiz_questions"] = questions
        session["ai_quiz_subject"] = subject
        # Send questions and options only, not correct answers.
        public_questions = [
            {
                "question": question["question"],
                "options": question["options"]
            }
            for question in questions
        ]

        return jsonify({"questions": public_questions})

    except Exception:
        app.logger.exception("AI Quiz generation failed")
        return jsonify({
            "error": "Unable to generate the quiz. Please try again."
        }), 503

@app.route("/ai-quiz/submit", methods=["POST"])
@login_required
def submit_ai_quiz():
    questions = session.get("ai_quiz_questions")
    subject = session.get("ai_quiz_subject")

    if not questions or not subject:
        return jsonify({
            "error": "Please generate a quiz before submitting."
        }), 400

    data = request.get_json(silent=True) or {}
    answers = data.get("answers")

    if not isinstance(answers, list) or len(answers) != len(questions):
        return jsonify({"error": "Invalid answers submitted."}), 400

    if any(type(answer) is not int or answer not in range(4) for answer in answers):
        return jsonify({"error": "Please answer every question."}), 400

    results = []
    score = 0

    for question, answer in zip(questions, answers):
        is_correct = answer == question["correct_answer"]

        if is_correct:
            score += 1

        results.append({
            "correct": is_correct,
            "explanation": question["explanation"]
        })

    total = len(questions)
    percentage = (score / total) * 100

    try:
        with get_db() as con:
            con.execute(
                """
                INSERT INTO quiz_results
                (student_id, subject, score, total, percentage)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session["student_id"],
                    subject,
                    score,
                    total,
                    percentage
                )
            )

        session.pop("ai_quiz_questions", None)
        session.pop("ai_quiz_subject", None)

        return jsonify({
            "score": score,
            "total": total,
            "percentage": round(percentage, 2),
            "results": results
        })

    except Exception:
        app.logger.exception("AI Quiz score saving failed")
        return jsonify({
            "error": "Your quiz was evaluated, but the score could not be saved."
        }), 500

@app.route("/adaptive-learning")
@login_required
def adaptive_learning():
    return render_template("adaptive_learning.html")

@app.route("/adaptive-learning/analyze")
@login_required
def analyze_learning_progress():
    student_id = session["student_id"]

    try:
        with get_db() as con:
            results = con.execute(
                """SELECT subject,
                          COUNT(*) AS quiz_count,
                          AVG(percentage) AS average_percentage
                   FROM quiz_results
                   WHERE student_id = ?
                   GROUP BY subject
                   ORDER BY average_percentage ASC""",
                (student_id,)
            ).fetchall()

        if not results:
            return jsonify({
                "error": "No quiz results found. Complete a quiz first to analyze your learning progress."
            }), 404

        total_quizzes = sum(row["quiz_count"] for row in results)

        total_average = sum(
            row["average_percentage"] * row["quiz_count"]
            for row in results
        ) / total_quizzes

        performance = [
            {
                "subject": row["subject"],
                "quizzes": row["quiz_count"],
                "average": round(row["average_percentage"], 2)
            }
            for row in results
        ]

        recommendations = generate_ai_response(
            prompt=(
                "Analyze this student's quiz performance and create "
                "a personalized adaptive learning plan.\n\n"
                f"Performance data: {json.dumps(performance)}\n\n"
                "Identify strong subjects, weak subjects, topics needing "
                "revision, and practical next study steps. Give a simple "
                "weekly improvement plan. Do not invent quiz data."
            ),
            system_prompt=(
                "You are LearnWise Adaptive Learning AI. "
                "Give supportive, practical and personalized educational "
                "recommendations based only on the supplied performance data."
            )
        )

        return jsonify({
            "total_quizzes": total_quizzes,
            "average_percentage": round(total_average, 2),
            "recommendations": recommendations
        })

    except Exception:
        app.logger.exception("Adaptive learning analysis failed")
        return jsonify({
            "error": "Unable to analyze learning progress. Please try again."
        }), 503

@app.errorhandler(404)
def not_found(_):
    return render_template("404.html"), 404

@app.errorhandler(500)
def server_error(_):
    return render_template("500.html"), 500

with app.app_context():
    init_db()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=False)
