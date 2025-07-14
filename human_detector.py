#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from ultralytics import YOLO
import time
import argparse
import csv
import os
import sys

class HumanDetector(Node):
    def __init__(self, input_source, yolo_model, csv_name):
        super().__init__('human_detector')

        self.model = YOLO(yolo_model)
        self.model.to('cuda')
        self.bridge = CvBridge()
        self.input_source = input_source

        # Initialize frame count and timing
        self.frame_count = 0
        self.start_time = time.time()
        # For calculating a more stable FPS over a window of frames
        self.fps_window_size = 30  # Calculate FPS over last 30 frames
        self.frame_times = []

        # Display current YOLO model
        self.get_logger().info(f"Running YOLO model: {yolo_model}")
        print(f"Running YOLO model: {yolo_model}")

        # Prepare CSV and video logging
        self.csv_file = self.get_unique_filename(f"{csv_name}.csv")
        self.video_file = self.get_unique_filename(f"{csv_name}.mp4")

        self.log_file = open(self.csv_file, mode='w', newline='')
        self.csv_writer = csv.writer(self.log_file)
        self.csv_writer.writerow(["Frame Number", "Confidence", "Latency (s)", "FPS", "People Count"])

        self.video_writer = None
        self.get_logger().info(f"Logging to CSV: {self.csv_file}")
        self.get_logger().info(f"Recording video: {self.video_file}")

        if self.input_source.startswith('/'):
            self.subscription = self.create_subscription(
                Image,
                self.input_source,
                self.image_callback,
                10)
            self.subscription
        else:
            self.cap = cv2.VideoCapture(self.input_source)
            if not self.cap.isOpened():
                self.get_logger().error(f"Failed to open camera: {self.input_source}")
                return

    def get_unique_filename(self, base_name):
        counter = 1
        filename = base_name
        while os.path.exists(filename):
            filename = f"{base_name.split('.')[0]}_{counter}.{base_name.split('.')[1]}"
            counter += 1
        return filename

    def calculate_fps(self):
        """Calculate a more stable FPS using a sliding window approach"""
        current_time = time.time()
        self.frame_times.append(current_time)
        
        # Keep only the last N frame times
        if len(self.frame_times) > self.fps_window_size:
            self.frame_times = self.frame_times[-self.fps_window_size:]
        
        # Calculate FPS based on the window
        if len(self.frame_times) > 1:
            time_diff = self.frame_times[-1] - self.frame_times[0]
            if time_diff > 0:
                return (len(self.frame_times) - 1) / time_diff
        return 0

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.process_frame(cv_image)
        except Exception as e:
            self.get_logger().error(f"Error processing image: {e}")

    def process_frame(self, frame):
        start_infer_time = time.time()

        results = self.model(frame, classes=[0])

        detections = results[0].boxes.data.cpu().numpy()

        detections = [det for det in detections if det[4] > 0.01]

        human_count = len(detections)

        for i, detection in enumerate(detections):
            x1, y1, x2, y2, confidence, _ = detection
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            label = f"Human {i + 1} {confidence:.2f}"
            cv2.putText(frame, label, (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        self.frame_count += 1
        
        # Calculate FPS using the sliding window method
        fps = self.calculate_fps()
        
        # Calculate detection latency
        latency = time.time() - start_infer_time

        # Draw info on frame
        cv2.putText(frame, f"YOLO Model: {os.path.basename(self.model.ckpt_path)}", (10, 30),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 60),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f"Total People: {human_count}", (10, 90),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.7, (0, 0,255), 2)
        cv2.putText(frame, f"Latency: {latency*1000:.1f}ms", (10, 120),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.7, (0, 0, 255), 2)

        # Initialize video writer if not already done
        if self.video_writer is None:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(self.video_file, fourcc, 20.0, (frame.shape[1], frame.shape[0]))

        # Write frame to video
        self.video_writer.write(frame)

        # Display frame
        cv2.imshow("Human Detection", frame)
        cv2.waitKey(1)

        # Log data
        self.log_data(human_count, fps, latency, detections)

    def log_data(self, human_count, fps, latency, detections):
        # If no detections, still log frame data with empty confidence
        if len(detections) == 0:
            self.csv_writer.writerow([self.frame_count, "", f"{latency:.4f}", f"{fps:.2f}", human_count])
        else:
            for detection in detections:
                confidence = detection[4]
                self.csv_writer.writerow([self.frame_count, f"{confidence:.2f}", f"{latency:.4f}", f"{fps:.2f}", human_count])

    def run_direct_camera(self):
        try:
            while rclpy.ok():
                ret, frame = self.cap.read()
                if not ret:
                    self.get_logger().error("Failed to read frame from camera")
                    break

                self.process_frame(frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        finally:
            # Ensure resources are properly closed even on errors
            self.cap.release()
            cv2.destroyAllWindows()
            self.log_file.close()
            if self.video_writer:
                self.video_writer.release()
            self.get_logger().info(f"Detection completed. CSV saved to {self.csv_file}")
            self.get_logger().info(f"Video saved to {self.video_file}")

def main(args=None):
    # Parse arguments while handling ROS args correctly
    parser = argparse.ArgumentParser(description="Human Detection using YOLOv8")
    parser.add_argument('--input', type=str, required=True,
                        help="Input source: ROS topic (e.g., /camera) or direct camera (e.g., /dev/video0)")
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help="Path to YOLOv8 model file (e.g., yolov8n.pt, yolov8s.pt)")
    parser.add_argument('--csv_name', type=str, default='detection_log',
                        help="Base name for CSV and video output files (without extension)")
    
    # Parse known args only
    args, unknown = parser.parse_known_args()

    rclpy.init(args=None)  # Don't pass args to rclpy.init()

    try:
        human_detector = HumanDetector(args.input, args.model, args.csv_name)

        if not args.input.startswith('/'):
            human_detector.run_direct_camera()
        else:
            rclpy.spin(human_detector)
    except KeyboardInterrupt:
        print("Detection stopped by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        # Clean up ROS resources
        rclpy.shutdown()

if __name__ == '__main__':
    main()