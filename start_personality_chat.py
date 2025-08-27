#!/usr/bin/env python3
"""
Startup script for Personality Chat with Llama-3.1-8B-Instruct
"""

import subprocess
import sys
import os

def install_requirements():
    """Install Flask requirements"""
    print("Installing Flask requirements...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements_flask.txt"])

def start_server():
    """Start the Flask server"""
    print("Starting Personality Chat Server...")
    print("=" * 50)
    print("🌐 Open your browser and go to: http://localhost:5000")
    print("=" * 50)
    
    # Run the Flask app
    subprocess.run([sys.executable, "app.py"])

if __name__ == "__main__":
    print("🤖 Personality Chat with Llama-3.1-8B-Instruct")
    print("=" * 50)
    
    # Check if requirements need to be installed
    try:
        import flask
        import flask_cors
    except ImportError:
        print("Flask dependencies not found. Installing...")
        install_requirements()
    
    # Start the server
    start_server()

