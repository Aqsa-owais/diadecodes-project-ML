#!/usr/bin/env python3
"""
Script to run the Diabetes Analysis Dashboard
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All requirements installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False
    return True

def run_streamlit():
    """Run the Streamlit dashboard"""
    try:
        print("🚀 Starting DiaDecode Dashboard...")
        print("📊 Dashboard will open in your browser automatically")
        print("🔗 If it doesn't open, go to: http://localhost:8501")
        print("\n" + "="*50)
        
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", "8501",
            "--server.address", "0.0.0.0"
        ])
    except KeyboardInterrupt:
        print("\n👋 Dashboard stopped by user")
    except Exception as e:
        print(f"❌ Error running dashboard: {e}")

def main():
    print("🩺 DiaDecode - Diabetes Analysis Dashboard")
    print("=" * 50)
    
    # Check if requirements.txt exists
    if not os.path.exists("requirements.txt"):
        print("❌ requirements.txt not found!")
        return
    
    # Install requirements
    print("📦 Installing requirements...")
    if not install_requirements():
        return
    
    # Run dashboard
    run_streamlit()

if __name__ == "__main__":
    main()