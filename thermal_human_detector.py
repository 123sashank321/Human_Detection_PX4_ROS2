#!/usr/bin/env python3
"""
Thermal Human Detection Script
Detects humans using YOLO thermal model with support for:
- Camera (webcam or device ID)
- Video file
- Image file

Usage:
    python thermal_human_detector.py --model yolo-thermal.pt --source camera
    python thermal_human_detector.py --model yolo-thermal.pt --source video.mp4
    python thermal_human_detector.py --model yolo-thermal.pt --source image.jpg
    python thermal_human_detector.py --model yolo-thermal.pt --source 0  # Camera device ID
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


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Thermal Human Detection using YOLO",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Use webcam (default camera)
    python thermal_human_detector.py --model yolo-thermal.pt --source camera

    # Use specific camera device
    python thermal_human_detector.py --model yolo-thermal.pt --source 0

    # Process video file
    python thermal_human_detector.py --model yolo-thermal.pt --source video.mp4

    # Process image
    python thermal_human_detector.py --model yolo-thermal.pt --source image.jpg --output result.jpg
        """
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="yolo-thermal.pt",
        help="Path to YOLO thermal model (default: yolo-thermal.pt)"
    )
    parser.add_argument(
        "--source", "-s",
        type=str,
        default="camera",
        help="Input source: 'camera', camera ID (0,1,..), video file, or image file"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output path for saving results (optional for video/image)"
    )
    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.5,
        help="Confidence threshold for detections (default: 0.5)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on: 'cuda' or 'cpu' (default: cuda)"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=True,
        help="Display results in window (default: True)"
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Don't display results (useful for headless processing)"
    )
    
    return parser.parse_args()


def get_source_type(source: str) -> str:
    """Determine the type of input source."""
    if source.lower() == "camera":
        return "camera"
    
    # Check if it's a camera device ID
    if source.isdigit():
        return "camera"
    
    # Check file extension
    _, ext = os.path.splitext(source.lower())
    image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"]
    video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"]
    
    if ext in image_extensions:
        return "image"
    elif ext in video_extensions:
        return "video"
    else:
        print(f"Warning: Unknown file extension '{ext}', treating as video")
        return "video"


def draw_detections(frame: np.ndarray, results, class_filter: list = None) -> np.ndarray:
    """
    Draw bounding boxes and labels on frame.
    
    Args:
        frame: Input image/frame
        results: YOLO detection results
        class_filter: List of class names to filter (e.g., ['person'])
    
    Returns:
        Annotated frame
    """
    annotated = frame.copy()
    
    if results[0].boxes is None or len(results[0].boxes) == 0:
        return annotated
    
    boxes = results[0].boxes
    names = results[0].names
    
    for box in boxes:
        # Get box coordinates
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        cls_name = names[cls_id]
        
        # Filter by class if specified
        if class_filter and cls_name.lower() not in [c.lower() for c in class_filter]:
            continue
        
        # Choose color based on class (green for person, blue for others)
        if cls_name.lower() in ['person', 'human', 'pedestrian']:
            color = (0, 255, 0)  # Green for humans
        else:
            color = (255, 128, 0)  # Blue for others
        
        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        
        # Draw label background
        label = f"{cls_name}: {conf:.2f}"
        (label_w, label_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        cv2.rectangle(
            annotated,
            (x1, y1 - label_h - 10),
            (x1 + label_w, y1),
            color,
            -1
        )
        
        # Draw label text
        cv2.putText(
            annotated,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2
        )
    
    return annotated


def count_humans(results, names_filter: list = ['person', 'human', 'pedestrian']) -> int:
    """Count number of humans detected."""
    if results[0].boxes is None:
        return 0
    
    count = 0
    boxes = results[0].boxes
    names = results[0].names
    
    for box in boxes:
        cls_id = int(box.cls[0])
        cls_name = names[cls_id]
        if cls_name.lower() in [n.lower() for n in names_filter]:
            count += 1
    
    return count


def process_camera(model: YOLO, source: str, args) -> None:
    """Process camera/webcam stream."""
    # Get camera device ID
    cam_id = 0 if source.lower() == "camera" else int(source)
    
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        print(f"Error: Could not open camera {cam_id}")
        sys.exit(1)
    
    print(f"Camera {cam_id} opened successfully. Press 'q' to quit.")
    
    # Optional: Set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    show_window = args.show and not args.no_show
    
    try:
        while not _shutdown_requested:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to read frame from camera")
                break
            
            # Run inference
            results = model(frame, conf=args.confidence, device=args.device, verbose=False)
            
            # Draw detections
            annotated = draw_detections(frame, results)
            
            # Count humans
            human_count = count_humans(results)
            
            # Add info overlay
            cv2.putText(
                annotated,
                f"Humans Detected: {human_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )
            cv2.putText(
                annotated,
                "Press 'q' to quit | Ctrl+C to exit",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )
            
            if show_window:
                cv2.imshow("Thermal Human Detection", annotated)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    
    except KeyboardInterrupt:
        print("\n[INFO] Keyboard interrupt received. Stopping camera...")
    finally:
        cap.release()
        if show_window:
            cv2.destroyAllWindows()
        print("Camera stream ended.")


def process_video(model: YOLO, source: str, args) -> None:
    """Process video file."""
    if not os.path.exists(source):
        print(f"Error: Video file not found: {source}")
        sys.exit(1)
    
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video: {source}")
        sys.exit(1)
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Processing video: {source}")
    print(f"Resolution: {width}x{height}, FPS: {fps:.2f}, Frames: {total_frames}")
    
    # Setup output video writer if output path specified
    out = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        print(f"Saving output to: {args.output}")
    
    show_window = args.show and not args.no_show
    frame_count = 0
    
    try:
        while cap.isOpened() and not _shutdown_requested:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run inference
            results = model(frame, conf=args.confidence, device=args.device, verbose=False)
            
            # Draw detections
            annotated = draw_detections(frame, results)
            
            # Count humans
            human_count = count_humans(results)
            
            # Add info overlay
            cv2.putText(
                annotated,
                f"Humans: {human_count} | Frame: {frame_count}/{total_frames}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )
            
            # Write to output
            if out:
                out.write(annotated)
            
            # Display
            if show_window:
                cv2.imshow("Thermal Human Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nProcessing stopped by user.")
                    break
            
            frame_count += 1
            print(f"\rProcessed: {frame_count}/{total_frames} frames ({100*frame_count/total_frames:.1f}%)", end="")
    
    except KeyboardInterrupt:
        print(f"\n[INFO] Keyboard interrupt received. Stopping video processing...")
    finally:
        cap.release()
        if out:
            out.release()
        if show_window:
            cv2.destroyAllWindows()
        
        print(f"\nVideo processing complete. Processed {frame_count} frames.")
        if args.output:
            print(f"Output saved to: {args.output}")


def process_image(model: YOLO, source: str, args) -> None:
    """Process single image."""
    if not os.path.exists(source):
        print(f"Error: Image file not found: {source}")
        sys.exit(1)
    
    image = cv2.imread(source)
    if image is None:
        print(f"Error: Could not read image: {source}")
        sys.exit(1)
    
    print(f"Processing image: {source}")
    print(f"Resolution: {image.shape[1]}x{image.shape[0]}")
    
    # Run inference
    results = model(image, conf=args.confidence, device=args.device, verbose=False)
    
    # Draw detections
    annotated = draw_detections(image, results)
    
    # Count humans
    human_count = count_humans(results)
    print(f"Humans detected: {human_count}")
    
    # Print all detections
    if results[0].boxes is not None:
        boxes = results[0].boxes
        names = results[0].names
        print("\nDetections:")
        for i, box in enumerate(boxes):
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = names[cls_id]
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            print(f"  {i+1}. {cls_name}: {conf:.2%} @ [{x1}, {y1}, {x2}, {y2}]")
    
    # Save output if specified
    if args.output:
        cv2.imwrite(args.output, annotated)
        print(f"\nOutput saved to: {args.output}")
    else:
        # Default output path
        base, ext = os.path.splitext(source)
        output_path = f"{base}_detected{ext}"
        cv2.imwrite(output_path, annotated)
        print(f"\nOutput saved to: {output_path}")
    
    # Display
    show_window = args.show and not args.no_show
    if show_window:
        cv2.imshow("Thermal Human Detection", annotated)
        print("Press any key to close (or Ctrl+C)...")
        # Use polling loop instead of blocking waitKey(0)
        while not _shutdown_requested:
            key = cv2.waitKey(100)  # 100ms timeout
            if key != -1:  # Any key pressed
                break
        cv2.destroyAllWindows()


def main():
    args = parse_args()
    
    # Check model file exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        print("Please provide a valid path to your YOLO thermal model (.pt file)")
        sys.exit(1)
    
    # Load model
    print(f"Loading model: {args.model}")
    try:
        model = YOLO(args.model)
        print(f"Model loaded successfully. Device: {args.device}")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Determine source type and process
    source_type = get_source_type(args.source)
    print(f"Source type: {source_type}")
    
    try:
        if source_type == "camera":
            process_camera(model, args.source, args)
        elif source_type == "video":
            process_video(model, args.source, args)
        elif source_type == "image":
            process_image(model, args.source, args)
        else:
            print(f"Error: Unknown source type for: {args.source}")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n[INFO] Program terminated by user.")
        cv2.destroyAllWindows()
        sys.exit(0)


if __name__ == "__main__":
    main()
