#!/usr/bin/env python3
"""
Face Recognition Dashboard
--------------------------
מפעיל שרת Web מקומי ופותח דפדפן אוטומטית.
קוד QR בטרמינל לגישה מהפלאפון.

Usage:
    python main.py
    python main.py --port 8080
    python main.py --camera 1   (מצלמה חיצונית)
"""

import argparse
import socket
import sys
import threading
import webbrowser


def _local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _print_qr(url: str):
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.make(fit=True)
        qr.print_ascii(invert=True)
    except ImportError:
        print("  (התקן qrcode לתצוגת QR:  pip install qrcode)")


def _check_deps():
    required = [
        ("fastapi",          "fastapi"),
        ("uvicorn",          "uvicorn"),
        ("insightface",      "insightface"),
        ("onnxruntime",      "onnxruntime"),
        ("duckduckgo_search","duckduckgo-search"),
    ]
    missing = []
    for imp, pkg in required:
        try:
            __import__(imp)
        except ImportError:
            missing.append(pkg)
    if missing:
        print("❌  חסרים packages:")
        for p in missing:
            print(f"   pip install {p}")
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description="Face Recognition Dashboard")
    p.add_argument("--port",   type=int, default=8000)
    p.add_argument("--camera", type=int, default=0,
                   help="אינדקס מצלמה (0 = ברירת מחדל)")
    args = p.parse_args()

    _check_deps()

    # Patch camera index before server imports it
    import src.camera as _cam_mod
    _cam_mod.SharedCamera.__init__.__defaults__ = (args.camera,)

    # Start model preload in background
    from src.recognizer import preload
    preload()

    ip          = _local_ip()
    port        = args.port
    local_url   = f"http://localhost:{port}"
    network_url = f"http://{ip}:{port}"

    print()
    print("┌──────────────────────────────────────────┐")
    print("│   🎭  Face Recognition Dashboard         │")
    print(f"│   🖥️   {local_url:<35}│")
    print(f"│   📱  {network_url:<36}│")
    print("└──────────────────────────────────────────┘")
    print()
    print("  סרוק עם הפלאפון:")
    _print_qr(network_url)
    print()
    print("  לעצירה: Ctrl+C")
    print()

    # Open browser after 1.5s
    threading.Timer(1.5, lambda: webbrowser.open(local_url)).start()

    import uvicorn
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
