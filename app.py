from flask import Flask, request, render_template, jsonify
from analyzer import extract_text, extract_skills, match_score, generate_feedback
import os

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        resume = request.files.get("resume")
        job_desc = request.form.get("job_desc", "")

        if not resume:
            return jsonify({"error": "No resume uploaded"}), 400
        if not job_desc.strip():
            return jsonify({"error": "No job description provided"}), 400

        path = os.path.join(app.config["UPLOAD_FOLDER"], resume.filename)
        resume.save(path)

        text = extract_text(path)
        if not text:
            return jsonify({"error": "Could not read PDF text"}), 400

        skills = extract_skills(text)
        score = match_score(text, job_desc)
        feedback = generate_feedback(score, skills, text)

        return jsonify({
            "score": score,
            "skills": skills,
            "feedback": feedback,
            "word_count": len(text.split())
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("Starting AI Resume Analyzer at http://localhost:5000")
    app.run(debug=True)
