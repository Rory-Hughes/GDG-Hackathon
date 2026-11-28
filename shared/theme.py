"""One place to brand the whole kit. Change these and every UI picks it up.

You can also override at run time with environment variables, e.g.
    APP_NAME="Team Rocket" ACCENT="#e11d48" python flask_app/app.py
"""
import os

THEME = {
    "app_name": os.getenv("APP_NAME", "Parking Lot Tracker"),
    "tagline": os.getenv("TAGLINE", "Parking occupancy"),
    "team": os.getenv("TEAM", "Recorded demo"),
    "accent": os.getenv("ACCENT", "#204f46"),   # hex colour: Streamlit, Flask, FastAPI
    "hue": os.getenv("HUE", "purple"),          # named hue for Gradio: red, orange, amber, green, blue, indigo, violet, purple, pink
    "footer": os.getenv("FOOTER", "Built in a weekend with the Hackathon UI Kit"),
}
