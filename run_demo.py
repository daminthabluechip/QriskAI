"""One command: python run_demo.py  -> creates .venv if needed, installs, launches the app."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(ROOT, ".venv")
PY = os.path.join(VENV, "Scripts" if os.name == "nt" else "bin", "python")


def main():
    if not os.path.exists(PY):
        print("Creating virtual environment (first run only)...")
        subprocess.check_call([sys.executable, "-m", "venv", VENV])
        subprocess.check_call([PY, "-m", "pip", "install", "-r", os.path.join(ROOT, "requirements.txt")])
    os.chdir(ROOT)
    subprocess.check_call([PY, "-m", "streamlit", "run", "app.py"])


if __name__ == "__main__":
    main()
