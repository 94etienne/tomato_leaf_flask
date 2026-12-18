"""Flask app factory. All routes support local inference without saving uploads."""
import logging

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

import settings
from inference import DiseaseClassifier, ModelUnavailable, RejectedInput, TomatoLeafGuard, decode_image, run_diagnosis

def create_app(guard=None, classifier=None):
    app = Flask(__name__)
    # Allow multipart overhead above the actual 8 MB per-file limit.
    app.config["MAX_CONTENT_LENGTH"] = settings.MAX_FILE_BYTES + 512 * 1024
    guard = guard if guard is not None else TomatoLeafGuard()
    classifier = classifier if classifier is not None else DiseaseClassifier()

    def reject(code, message, status):
        return jsonify(status="rejected", code=code, message=message), status

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        # Do not falsely claim the checkpoint is ready until it has loaded.
        return jsonify(status="online", screening_loaded=bool(guard.loaded),
                       disease_model_loaded=bool(classifier.loaded))

    @app.get("/api/model")
    def model_info():
        cfg = classifier.config
        return jsonify(
            architecture=cfg["architecture"],
            classes=classifier.class_names,
            selected_stage=cfg["selected_stage"],
            deployment_format=cfg["selected_deployment_format"],
            test_metrics=cfg["selected_deployment_test_metrics"],
            test_images=cfg["split_counts"]["test"],
            input_shape=cfg["input_shape"],
            model_screening="CLIP zero-shot semantic screening plus confidence abstention"
        )

    @app.post("/api/predict")
    def predict():
        files = request.files.getlist("image")
        if len(files) != 1 or not files[0].filename:
            return reject("missing_image", "Upload exactly one image in the image field.", 400)
        try:
            img = decode_image(files[0].stream.read(settings.MAX_FILE_BYTES + 1))
            explain = request.form.get("explain", "true").lower() not in {"0", "false", "no"}
            return jsonify(run_diagnosis(img, guard, classifier, explain=explain))
        except RejectedInput as exc:
            return reject(exc.code, exc.message, exc.status)
        except ModelUnavailable:
            app.logger.exception("Required inference service unavailable")
            return jsonify(status="error", code="model_unavailable",
                           message="A validation or prediction model is unavailable. No diagnosis was made. Check server setup and retry."), 503
        except Exception:
            app.logger.exception("Unexpected inference error")
            return jsonify(status="error", code="inference_error",
                           message="Analysis could not be completed. No diagnosis was made."), 500

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return reject("file_too_large", "Choose an image smaller than 8 MB.", 413)

    @app.after_request
    def secure_response(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response
    return app

# Waitress expects a module-level WSGI app. Models are lazy-loaded and reused.
app = create_app()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(host="127.0.0.1", port=settings.PORT, debug=False, use_reloader=False)
