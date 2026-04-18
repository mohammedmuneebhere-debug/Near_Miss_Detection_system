from __future__ import annotations

import argparse
from pathlib import Path

import requests

from ai_engine.near_miss import process_video


def main():
    parser = argparse.ArgumentParser(description="Run near-miss AI and push alerts to FastAPI.")
    parser.add_argument("--video", type=str, default="test_videos/4.mp4")
    parser.add_argument("--api", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--model", type=str, default="yolo11l.pt")
    args = parser.parse_args()

    alerts = process_video(video_path=Path(args.video), model_path=args.model)
    response = requests.post(f"{args.api}/alerts/bulk", json=alerts, timeout=30)
    response.raise_for_status()
    print(response.json())


if __name__ == "__main__":
    main()
