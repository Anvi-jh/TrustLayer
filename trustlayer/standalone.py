"""Standalone Flask entrypoint for hosting TrustLayer online without Data Formulator."""
import os
from pathlib import Path

from flask import Flask, send_file

from .web import bp


def create_app():
    app = Flask(__name__)
    max_mb = int(os.environ.get("TRUSTLAYER_MAX_UPLOAD_MB", 150))
    app.config["MAX_CONTENT_LENGTH"] = max_mb * 1024 * 1024
    app.register_blueprint(bp)

    @app.get("/")
    def index():
        return send_file(Path(__file__).with_name("page.html"))

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    print(f"TrustLayer standalone running at http://localhost:{port}/")
    app.run(host="0.0.0.0", port=port)
