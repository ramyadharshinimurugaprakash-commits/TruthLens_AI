
import os
import uuid
from pathlib import Path

from flask import Flask, render_template, jsonify, request
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError

from detection.ai_detector import detect_ai_image

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
import os

UPLOAD_DIR = Path("/tmp/truthlens_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_UPLOAD_SIZE = 10 * 1024 * 1024


def create_app():
    app = Flask(__name__)

    app.config["SECRET_KEY"] = os.getenv(
        "SECRET_KEY", "development-secret-key"
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE

    UPLOAD_DIR.mkdir(exist_ok=True)

    @app.route("/")
    def home():
        return render_template("index.html")

    @app.route("/health")
    def health():
        return jsonify({
            "product": "TruthLens AI",
            "status": "running",
            "version": "0.2.0"
        })

    @app.route("/upload", methods=["POST"])
    def upload_image():
        if "image" not in request.files:
            return jsonify({"error": "Please select an image."}), 400

        file = request.files["image"]

        if file.filename == "":
            return jsonify({"error": "No image selected."}), 400

        extension = Path(file.filename).suffix.lower().lstrip(".")

        if extension not in ALLOWED_EXTENSIONS:
            return jsonify({
                "error": "Only JPG, JPEG, PNG and WEBP images are allowed."
            }), 400

        try:
            image = Image.open(file.stream)
            image.verify()

            file.stream.seek(0)
            image = Image.open(file.stream)

            if image.width < 1 or image.height < 1:
                raise ValueError("Invalid image dimensions.")

            if image.width * image.height > 25_000_000:
                return jsonify({
                    "error": "Image dimensions are too large."
                }), 400

        except (UnidentifiedImageError, OSError, ValueError):
            return jsonify({
                "error": "The uploaded file is not a valid image."
            }), 400

        filename = f"{uuid.uuid4().hex}.{extension}"
        save_path = UPLOAD_DIR / filename

        file.stream.seek(0)
        file.save(save_path)

        try:
            result = detect_ai_image(str(save_path))

            return jsonify({
                "message": "Image analysis completed!",
                "filename": filename,
                "prediction": result["prediction"],
                "confidence": result["confidence"],
                "fake_probability": result["fake_probability"],
                "real_probability": result["real_probability"],
                "notice": (
                    "Experimental result from a CIFAKE-trained model. "
                    "Not proof of image authenticity."
                )
            }), 200

        except Exception:
            app.logger.exception("Image analysis failed")

            return jsonify({
                "error": "Image uploaded, but AI analysis failed."
            }), 500

    @app.errorhandler(413)
    def file_too_large(error):
        return jsonify({
            "error": "Image size must be 10 MB or less."
        }), 413

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True)

