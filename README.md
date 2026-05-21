# DriveInsight
AI-powered ADAS validation platform that analyzes dashcam footage in real time to detect collisions, lane departures, pedestrians, vehicles, and other critical road events using YOLOv8, OpenCV, and deep learning models.

## Features
* Collision probability prediction
* Object detection using YOLOv8
* Lane departure detection with OpenCV
* Pre-collision warning system
* Timestamped event timeline
* QA-ready report generation

## Tech Stack
* Python
* FastAPI
* YOLOv8
* OpenCV
* PyTorch

## AI Pipeline
1. **BADAS-Open** for collision probability estimation
2. **YOLOv8n** for real-time object detection
3. **Hough Lane Detection** for lane departure analysis

## Pre-Collision Warnings
* ⚠️ T-4s — Potential hazard ahead
* 🚨 T-2s — Collision risk elevated
* 🔴 T-1s — Collision imminent / AEB triggered

## Industry Alignment
* ISO 26262 ASIL-B
* EURO NCAP 2025

## Team
Developed as a Advanced AI project where system focused on real-world automotive safety validation and AI-powered driving analytics.
