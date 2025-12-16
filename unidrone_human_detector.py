#!/usr/bin/env python3
"""
Unidrone Human Detection Script
Detects humans and other objects using Unidrone YOLOv8 model.

Supported Classes:
    0 -> Person (people, cyclists, swimmers, etc.)
    1 -> Bike (bikes, mopeds, motorbikes)
    2 -> LightVehicle (cars, vans, pickups)
    3 -> Truck (commercial vehicles)
    4 -> Bus
    5 -> Boat (boats, kayaks, surfboards)
    6 -> Digger (construction vehicles, tractors)

Usage:
    python unidrone_human_detector.py --source camera
    python unidrone_human_detector.py --source video.mp4 --output result.mp4
    python unidrone_human_detector.py --source image.jpg
    python unidrone_human_detector.py --source 0  # Camera device ID
"""

import argparse
import cv2
import sys
import os
import signal
import numpy as np
from ultralytics import YOLO

# Global flag for graceful shutdown
_shutdown_requested = False

def signal_handler(signum, frame):
    """Handle Ctrl+C signal."""
    global _shutdown_requested
    _shutdown_requested = True
    print("\n[INFO] Ctrl+C received. Shutting down gracefully...")

# Register signal handler
signal.signal(signal.SIGINT, signal_handler)


# Unidrone class names
UNIDRONE_CLASSES = {
    0: 'Person',
    1: 'Bike',
    2: 'LightVehicle',
    3: 'Truck',
    4: 'Bus',
    5: 'Boat',
    6: 'Digger'
}

# Colors for each class (BGR format)
CLASS_COLORS = {
    'Person': (0, 255, 0),       # Green
    'Bike': (255, 165, 0),       # Orange
    'LightVehicle': (255, 0, 0), # Blue
    'Truck': (0, 0, 255),        # Red
    'Bus': (255, 255, 0),        # Cyan
    'Boat': (255, 0, 255),       # Magenta
    'Digger': (0, 255, 255),     # Yellow
}


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Unidrone Human Detection using YOLOv8",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="unidrone_yolov8m_640px.pt",
        help="Path to Unidrone model (default: unidrone_yolov8m_640px.pt)"
    )
    parser.add_argument(
        "--source", "-s",
        type=str,
        default="camera",
        help="Input: 'camera', camera ID (0,1,..), video file, or image file"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output path for saving results (optional)"
    )
    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.4,
        help="Confidence threshold (default: 0.4)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device: 'cuda' or 'cpu' (default: cuda)"
    )
    parser.add_argument(
        "--humans-only",
        action="store_true",
        help="Only detect and display humans (Person class)"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Don't display results window"
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=640,
        help="Inference image size (default: 640)"
    )
    
    return parser.parse_args()


def get_source_type(source: str) -> str:
    """Determine input source type."""
    if source.lower() == "camera":
        return "camera"
    if source.isdigit():
        return "camera"
    
    _, ext = os.path.splitext(source.lower())
    image_exts = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"]
    video_exts = [".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"]
    
    if ext in image_exts:
        return "image"
    elif ext in video_exts:
        return "video"
    return "video"


def draw_detections(frame: np.ndarray, results, humans_only: bool = False) -> tuple:
    """
    Draw bounding boxes and labels on frame.
    
    Returns:
        (annotated_frame, human_count, total_detections)
    """
    annotated = frame.copy()
    human_count = 0
    total_count = 0
    
    if results[0].boxes is None or len(results[0].boxes) == 0:
        return annotated, 0, 0
    
    boxes = results[0].boxes
    
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        
        # Get class name
        cls_name = UNIDRONE_CLASSES.get(cls_id, f"Class_{cls_id}")
        
        # Count humans
        if cls_name == 'Person':
            human_count += 1
        
        # Skip non-humans if humans_only flag is set
        if humans_only and cls_name != 'Person':
            continue
        
        total_count += 1
        
        # Get color for this class
        color = CLASS_COLORS.get(cls_name, (128, 128, 128))
        
        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        
        # Draw corner accents for better visibility
        corner_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
        # Top-left
        cv2.line(annotated, (x1, y1), (x1 + corner_len, y1), color, 3)
        cv2.line(annotated, (x1, y1), (x1, y1 + corner_len), color, 3)
        # Top-right
        cv2.line(annotated, (x2, y1), (x2 - corner_len, y1), color, 3)
        cv2.line(annotated, (x2, y1), (x2, y1 + corner_len), color, 3)
        # Bottom-left
        cv2.line(annotated, (x1, y2), (x1 + corner_len, y2), color, 3)
        cv2.line(annotated, (x1, y2), (x1, y2 - corner_len), color, 3)
        # Bottom-right
        cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), color, 3)
        cv2.line(annotated, (x2, y2), (x2, y2 - corner_len), color, 3)
        
        # Label with background
        label = f"{cls_name}: {conf:.0%}"
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(annotated, (x1, y1 - lh - 8), (x1 + lw + 4, y1), color, -1)
        cv2.putText(annotated, label, (x1 + 2, y1 - 4), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    
    return annotated, human_count, total_count


def add_overlay(frame: np.ndarray, human_count: int, total_count: int, 
                fps: float = None, frame_num: int = None, total_frames: int = None) -> np.ndarray:
    """Add info overlay to frame."""
    h, w = frame.shape[:2]
    
    # Semi-transparent overlay background
    overlay = frame.copy()
    cv2.rectangle(overlay, (5, 5), (250, 90), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    
    # Human count
    cv2.putText(frame, f"Humans: {human_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Total detections
    cv2.putText(frame, f"Total Objects: {total_count}", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # FPS or frame info
    if fps is not None:
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    elif frame_num is not None and total_frames is not None:
        cv2.putText(frame, f"Frame: {frame_num}/{total_frames}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    return frame


def process_camera(model: YOLO, source: str, args) -> None:
    """Process camera stream."""
    cam_id = 0 if source.lower() == "camera" else int(source)
    
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        print(f"Error: Could not open camera {cam_id}")
        sys.exit(1)
    
    print(f"Camera {cam_id} opened. Press 'q' to quit, 's' to save screenshot.")
    
    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    fps_counter = 0
    fps_start = cv2.getTickCount()
    current_fps = 0.0
    
    try:
        while not _shutdown_requested:
            ret, frame = cap.read()
            if not ret:
                print("Error reading frame")
                break
            
            # Inference
            results = model(frame, conf=args.confidence, device=args.device, 
                           imgsz=args.img_size, verbose=False)
            
            # Draw detections
            annotated, human_count, total_count = draw_detections(
                frame, results, args.humans_only
            )
            
            # Calculate FPS
            fps_counter += 1
            if fps_counter >= 10:
                fps_end = cv2.getTickCount()
                current_fps = fps_counter / ((fps_end - fps_start) / cv2.getTickFrequency())
                fps_counter = 0
                fps_start = cv2.getTickCount()
            
            # Add overlay
            annotated = add_overlay(annotated, human_count, total_count, fps=current_fps)
            
            if not args.no_display:
                cv2.imshow("Unidrone Human Detection", annotated)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    filename = f"screenshot_{cv2.getTickCount()}.jpg"
                    cv2.imwrite(filename, annotated)
                    print(f"Screenshot saved: {filename}")
    
    except KeyboardInterrupt:
        print("\n[INFO] Keyboard interrupt received. Stopping camera...")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera stream ended.")


def process_video(model: YOLO, source: str, args) -> None:
    """Process video file."""
    if not os.path.exists(source):
        print(f"Error: Video not found: {source}")
        sys.exit(1)
    
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video: {source}")
        sys.exit(1)
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Processing: {source}")
    print(f"Resolution: {width}x{height}, FPS: {fps:.2f}, Frames: {total_frames}")
    
    # Output writer
    out = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        print(f"Output: {args.output}")
    
    frame_count = 0
    total_humans = 0
    
    try:
        while cap.isOpened() and not _shutdown_requested:
            ret, frame = cap.read()
            if not ret:
                break
            
            results = model(frame, conf=args.confidence, device=args.device,
                           imgsz=args.img_size, verbose=False)
            
            annotated, human_count, total_count = draw_detections(
                frame, results, args.humans_only
            )
            total_humans = max(total_humans, human_count)
            
            annotated = add_overlay(annotated, human_count, total_count,
                                   frame_num=frame_count, total_frames=total_frames)
            
            if out:
                out.write(annotated)
            
            if not args.no_display:
                cv2.imshow("Unidrone Human Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nStopped by user.")
                    break
            
            frame_count += 1
            progress = 100 * frame_count / total_frames
            print(f"\rProgress: {frame_count}/{total_frames} ({progress:.1f}%) | Max humans: {total_humans}", end="")
    
    except KeyboardInterrupt:
        print(f"\n[INFO] Keyboard interrupt received. Stopping video processing...")
    finally:
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        
        print(f"\nDone. Processed {frame_count} frames. Max humans detected: {total_humans}")
        if args.output:
            print(f"Output saved: {args.output}")


def process_image(model: YOLO, source: str, args) -> None:
    """Process single image."""
    if not os.path.exists(source):
        print(f"Error: Image not found: {source}")
        sys.exit(1)
    
    image = cv2.imread(source)
    if image is None:
        print(f"Error: Could not read image: {source}")
        sys.exit(1)
    
    print(f"Processing: {source} ({image.shape[1]}x{image.shape[0]})")
    
    results = model(image, conf=args.confidence, device=args.device,
                   imgsz=args.img_size, verbose=False)
    
    annotated, human_count, total_count = draw_detections(
        image, results, args.humans_only
    )
    
    print(f"\n{'='*40}")
    print(f"DETECTION RESULTS")
    print(f"{'='*40}")
    print(f"Humans detected: {human_count}")
    print(f"Total objects: {total_count}")
    
    # Print detailed detections
    if results[0].boxes is not None and len(results[0].boxes) > 0:
        print(f"\nDetailed Results:")
        for i, box in enumerate(results[0].boxes):
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = UNIDRONE_CLASSES.get(cls_id, f"Class_{cls_id}")
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            print(f"  {i+1}. {cls_name}: {conf:.1%} @ [{x1}, {y1}, {x2}, {y2}]")
    
    # Save output
    output_path = args.output
    if not output_path:
        base, ext = os.path.splitext(source)
        output_path = f"{base}_detected{ext}"
    
    cv2.imwrite(output_path, annotated)
    print(f"\nOutput saved: {output_path}")
    
    if not args.no_display:
        cv2.imshow("Unidrone Human Detection", annotated)
        print("\nPress any key to close (or Ctrl+C)...")
        # Use polling loop instead of blocking waitKey(0)
        while not _shutdown_requested:
            key = cv2.waitKey(100)  # 100ms timeout
            if key != -1:  # Any key pressed
                break
        cv2.destroyAllWindows()


def main():
    args = parse_args()
    
    # Find model file
    model_paths = [
        args.model,
        f"unidrone/{args.model}",
        "unidrone/unidrone_yolov8m_640px/unidrone_yolov8m_640px/weights/best.pt",
        "unidrone_yolov8m_640px.pt",
    ]
    
    model_path = None
    for path in model_paths:
        if os.path.exists(path):
            model_path = path
            break
    
    if model_path is None:
        print(f"Error: Model not found. Tried: {model_paths}")
        sys.exit(1)
    
    print(f"Loading model: {model_path}")
    try:
        model = YOLO(model_path)
        print(f"Model loaded. Device: {args.device}")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Process based on source type
    source_type = get_source_type(args.source)
    print(f"Source type: {source_type}")
    
    try:
        if source_type == "camera":
            process_camera(model, args.source, args)
        elif source_type == "video":
            process_video(model, args.source, args)
        elif source_type == "image":
            process_image(model, args.source, args)
    except KeyboardInterrupt:
        print("\n[INFO] Program terminated by user.")
        cv2.destroyAllWindows()
        sys.exit(0)


if __name__ == "__main__":
    main()
