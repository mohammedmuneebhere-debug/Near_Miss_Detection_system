# Near-Miss AI: Intelligent Traffic Safety and Driver Alert System

This project is a full-stack traffic safety platform that detects near-miss interactions from traffic video, tracks risky vehicles, stores alert history, and visualizes alerts on a dashboard.

The implementation reuses the core approach from `Original.ipynb`:

- Ultralytics YOLOv11 detection and tracking (`model.track(..., persist=True)`)
- Vehicle class filtering (`[1,2,3,5,6,7]`)
- Frame-wise analysis extended to near-miss risk scoring

## Project Structure

- `Original.ipynb` - experiment notebook (base logic)
- `test_videos/4.mp4` - sample traffic video
- `ai_engine/near_miss.py` - near-miss detection pipeline
- `ai_engine/push_alerts.py` - sends AI alerts to backend
- `backend/main.py` - FastAPI server
- `backend/database.py` - SQLite setup and access
- `backend/models.py` - request/response models
- `frontend/` - React + Vite dashboard

## Setup

1. Create and activate a Python virtual environment.
2. Install Python dependencies:
   `pip install -r requirements.txt`
3. Install frontend dependencies:
   `cd frontend && npm install`

## Run Backend

From project root:

`uvicorn backend.main:app --reload`

API endpoints:

- `GET /health`
- `GET /alerts`
- `GET /alerts/{id}`
- `POST /alerts`
- `POST /alerts/bulk`
- `GET /stats`
- `GET /analytics`
- `POST /process-video` (upload video and run AI pipeline)
- `POST /seed`

## Run Frontend

From `frontend/`:

`npm run dev`

Open [http://localhost:5173](http://localhost:5173).

## Interactive Features

- Click **Seed Demo Data (Upload Your Video)** to select a local video from your system.
- Backend processes uploaded video and stores alerts automatically.
- High-risk vehicle snapshots are extracted and shown with action labels.
- Analytics page includes:
  - safe vs high-risk vehicle chart
  - action distribution bars
  - critical alert timeline graph

## Run AI Engine

### Process video and export outputs

From project root:

`python -m ai_engine.near_miss --video test_videos/4.mp4 --output-video outputs/processed_near_miss.mp4 --output-csv outputs/alerts.csv`

### Process and push alerts directly to FastAPI

`python -m ai_engine.push_alerts --video test_videos/4.mp4 --api http://127.0.0.1:8000`

## Output

- Annotated output video in `outputs/`
- Alert CSV in `outputs/alerts.csv`
- Alert records in `alerts.db`
- Real-time dashboard view in frontend


## Author:- Siri Vennela (CS.E-AI&ML, 3rd year)

