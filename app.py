import os
from tracemalloc import start
from flask import Flask, render_template, request, flash
from werkzeug.utils import secure_filename
from news_detector import predict_news, model_status
from media_detector import analyze_media

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "mp4", "avi", "mov", "mkv"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = "change-this-secret-key"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def home():
    return render_template("index.html", news_ready=model_status())


@app.route("/news", methods=["GET", "POST"])
def news():
    result = None
    if request.method == "POST":
        text = request.form.get("news_text", "").strip()
        if len(text) < 20:
            flash("Please enter at least 20 characters of news text.")
        else:
            result = predict_news(text)
    return render_template("news.html", result=result, news_ready=model_status())


@app.route("/deepfake", methods=["GET", "POST"])
def deepfake():
    result = None
    if request.method == "POST":
        uploaded = request.files.get("media")
        if not uploaded or not uploaded.filename:
            flash("Please select an image or video.")
        elif not allowed_file(uploaded.filename):
            flash("Unsupported file type. Upload JPG, PNG, WEBP, MP4, AVI, MOV or MKV.")
        else:
            filename = secure_filename(uploaded.filename)
            # Add a simple unique prefix to avoid overwriting files with the same name.
            import uuid
            safe_name = uuid.uuid4().hex[:8] + "_" + filename
            path = os.path.join(app.config["UPLOAD_FOLDER"], safe_name)
            uploaded.save(path)
            result = analyze_media(path)
            result["filename"] = filename
    return render_template("deepfake.html", result=result)


@app.errorhandler(413)
def too_large(_error):
    flash("File is too large. Maximum upload size is 50 MB.")
    return render_template("deepfake.html", result=None), 413


if __name__ == "__main__":
    app.run(debug=True)
