"""WSGI module for production servers (e.g. gunicorn wsgi:app)."""
from trustlayer.standalone import app

__all__ = ["app"]
