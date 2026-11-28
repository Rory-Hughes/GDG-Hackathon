"""Serve the Parking Lot Tracker recorded demo locally."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flask import Flask, render_template  # noqa: E402

from shared.theme import THEME  # noqa: E402

app = Flask(
    __name__,
    template_folder=str(ROOT / "shared" / "templates"),
    static_folder=str(ROOT / "shared" / "static"),
    static_url_path="/static",
)


@app.get("/")
def index():
    return render_template("index.html", theme=THEME, framework="Flask")


@app.get("/health")
def health():
    return {"ok": True, "framework": "flask"}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")))
