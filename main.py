#!/usr/bin/env python3
"""
Face Recognition Dashboard
--------------------------
Usage:
    python main.py
    python main.py --camera 1
"""

import argparse

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0)
    args = p.parse_args()

    try:
        import face_recognition
    except ImportError:
        print("ERROR: face-recognition לא מותקן.")
        print("הרץ:  pip install face-recognition")
        return

    try:
        import customtkinter
    except ImportError:
        print("ERROR: customtkinter לא מותקן.")
        print("הרץ:  pip install customtkinter")
        return

    from src.camera import SharedCamera
    from src.ui.app import App

    app = App()
    app.camera._index = args.camera
    app.run()


if __name__ == "__main__":
    main()
