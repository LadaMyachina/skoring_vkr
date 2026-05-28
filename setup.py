import os
import sys


def setup_project():
    """Initial setup for the project"""
    print("Setting up Credit Risk Scoring System...")
    print()

    # Create necessary directories
    dirs = [
        "logs",
        "data/raw",
        "data/processed",
        "data/synthetic",
        "models/training",
        "models/inference",
        "models/experiments",
        "backend/api",
        "backend/database",
        "backend/migrations",
        "backend/services",
        "frontend/templates",
        "frontend/static/css",
        "frontend/static/js",
        "utils",
        "config",
        "tests",
    ]

    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"✓ Created directory: {dir_path}")

    print()
    print("Setup complete!")
    print()
    print("Next steps:")
    print("1. Create virtual environment: python -m venv venv")
    print("2. Activate it and install dependencies: pip install -r requirements.txt")
    print("3. Place your dataset in data/raw/credit_data.csv")
    print("4. Start training: python models/training/train.py")
    print("5. Run the server: python backend/app.py")


if __name__ == "__main__":
    setup_project()
