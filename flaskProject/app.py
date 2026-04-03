from flask import Flask, render_template, request
import os
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

STOP_WORDS = {
    "a", "an", "and", "the", "for", "to", "of", "in", "on", "at", "by",
    "with", "is", "are", "was", "were", "be", "as", "or", "from", "that",
    "this", "it", "looking", "candidate"
}


def extract_text(file_path):
    text = ""

    with open(file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + " "

    return text


def clean_words(text):
    raw_words = text.lower().split()
    cleaned_words = []

    for word in raw_words:
        clean_word = word.strip(".,!?():;\"'[]{}")
        if clean_word != "" and clean_word not in STOP_WORDS:
            cleaned_words.append(clean_word)

    return cleaned_words


def find_matched_keywords(resume_text, job_desc):
    matched_words = []
    resume_text = resume_text.lower()

    job_words = clean_words(job_desc)

    for word in job_words:
        if word in resume_text and word not in matched_words:
            matched_words.append(word)

    return matched_words


def ai_score_resume(resume_text, job_desc):
    documents = [resume_text, job_desc]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(documents)

    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])

    return round(similarity[0][0] * 100, 2)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    matches = []

    if request.method == "POST":
        if "resume" not in request.files:
            result = "No file was uploaded."
            return render_template("index.html", result=result, matches=matches)

        file = request.files["resume"]
        job_desc = request.form.get("job_desc", "").strip()

        if file.filename == "":
            result = "Please choose a resume PDF file."
            return render_template("index.html", result=result, matches=matches)

        if job_desc == "":
            result = "Please paste a job description."
            return render_template("index.html", result=result, matches=matches)

        if not os.path.exists(UPLOAD_FOLDER):
            os.makedirs(UPLOAD_FOLDER)

        file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(file_path)

        try:
            resume_text = extract_text(file_path)

            if resume_text.strip() == "":
                result = "Could not extract text from this PDF."
            else:
                score = ai_score_resume(resume_text, job_desc)
                matches = find_matched_keywords(resume_text, job_desc)
                result = f"Candidate Match Score: {score}%"

        except Exception as e:
            result = f"Error reading resume: {str(e)}"

    return render_template("index.html", result=result, matches=matches)


if __name__ == "__main__":
    app.run(debug=True)