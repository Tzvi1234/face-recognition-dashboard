#!/usr/bin/env python3
"""
Face Recognition Dashboard
---------------------------
Usage:
    python main.py
    python main.py --camera 1
"""

import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0,
                   help="מספר מצלמה (default: 0)")
    args = p.parse_args()

    try:
        import insightface        # noqa: F401
        import onnxruntime        # noqa: F401
    except ImportError:
        print("ERROR: insightface / onnxruntime לא מותקנים.")
        print("הרץ:  pip install insightface onnxruntime")
        return

    try:
        import customtkinter      # noqa: F401
    except ImportError:
        print("ERROR: customtkinter לא מותקן.")
        print("הרץ:  pip install customtkinter")
        return

    # טעינת המודל מתחילה ב-background לפני שהחלון נפתח
    from src.recognizer import preload
    preload()

    from src.ui.app import App
    app = App()
    app.camera._index = args.camera
    app.run()


if __name__ == "__main__":
    main()
