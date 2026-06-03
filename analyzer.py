import pdfplumber
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Skill dictionary ──────────────────────────────────────────────────────────
SKILLS = {
    "Programming Languages": ["python", "java", "javascript", "c++", "c#", "ruby", "php", "swift", "kotlin", "r", "go", "typescript"],
    "Web / Frameworks":      ["react", "angular", "vue", "django", "flask", "node.js", "fastapi", "spring", "html", "css"],
    "Data & ML":             ["machine learning", "deep learning", "nlp", "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy", "matplotlib", "data analysis", "neural network"],
    "Databases":             ["sql", "mysql", "postgresql", "mongodb", "redis", "sqlite", "oracle", "nosql"],
    "Cloud & DevOps":        ["aws", "azure", "gcp", "docker", "kubernetes", "jenkins", "git", "github", "ci/cd", "linux"],
    "Soft Skills":           ["communication", "leadership", "teamwork", "problem solving", "project management", "agile", "scrum"],
}

# ── PDF Text Extraction ───────────────────────────────────────────────────────
def extract_text(pdf_path: str) -> str:
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        raise RuntimeError(f"Failed to read PDF: {e}")
    return text.strip()

# ── Skill Extraction ──────────────────────────────────────────────────────────
def extract_skills(text: str) -> dict:
    text_lower = text.lower()
    found = {}
    for category, skills in SKILLS.items():
        matched = [s for s in skills if re.search(r'\b' + re.escape(s) + r'\b', text_lower)]
        if matched:
            found[category] = matched
    return found

# ── Match Score (TF-IDF Cosine Similarity) ───────────────────────────────────
def match_score(resume_text: str, job_desc: str) -> float:
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        vectors = vectorizer.fit_transform([resume_text.lower(), job_desc.lower()])
        score = cosine_similarity(vectors[0], vectors[1])[0][0]
        return round(score * 100, 1)
    except Exception:
        return 0.0

# ── Feedback Generation ───────────────────────────────────────────────────────
def generate_feedback(score: float, skills: dict, resume_text: str) -> list:
    tips = []

    # Score-based advice
    if score >= 75:
        tips.append("✅ Excellent match! Your resume aligns very well with the job description.")
    elif score >= 50:
        tips.append("🟡 Good match. A few more relevant keywords could boost your chances.")
    elif score >= 30:
        tips.append("🟠 Moderate match. Consider tailoring your resume more closely to the job.")
    else:
        tips.append("🔴 Low match. Rewrite your resume to reflect the job description keywords.")

    # Skills advice
    total_skills = sum(len(v) for v in skills.values())
    if total_skills == 0:
        tips.append("⚠️ No recognizable skills found. Ensure your skills section uses standard terms.")
    elif total_skills < 5:
        tips.append("💡 Add more technical and soft skills relevant to your target role.")
    else:
        tips.append(f"👍 {total_skills} skills identified across {len(skills)} categories.")

    # Content length advice
    word_count = len(resume_text.split())
    if word_count < 200:
        tips.append("📝 Your resume seems too short. Add more detail about your experience.")
    elif word_count > 800:
        tips.append("✂️ Your resume may be too long. Try to keep it concise (1-2 pages ideal).")
    else:
        tips.append("📄 Good resume length. Well-balanced content.")

    # Missing sections check
    lower = resume_text.lower()
    if "experience" not in lower and "work" not in lower:
        tips.append("⚠️ No work experience section detected. Add your work history.")
    if "education" not in lower:
        tips.append("⚠️ No education section detected. Add your academic background.")
    if "project" not in lower:
        tips.append("💡 Consider adding a Projects section to showcase hands-on work.")

    return tips
