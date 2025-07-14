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
import asyncio
import threading
from mavsdk import System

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

        # FPS Calculation
        self.fps_window_size = 30
        self.frame_times = []

        # Display current YOLO model
        self.get_logger().info(f"Running YOLO model: {yolo_model}")

        # Prepare CSV and frame logging
        self.csv_file = self.get_unique_filename(f"{csv_name}.csv")
        self.frame_dir = self.get_unique_filename(csv_name)

        os.makedirs(self.frame_dir, exist_ok=True)

        self.log_file = open(self.csv_file, mode='w', newline='')
        self.csv_writer = csv.writer(self.log_file)
        self.csv_writer.writerow(["Frame Number", "Confidence", "Latency (s)", "FPS", "People Count", "X", "Y", "Z"])

        self.get_logger().info(f"Logging to CSV: {self.csv_file}")
        self.get_logger().info(f"Saving frames to: {self.frame_dir}")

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

        # Start async task to track drone position
        threading.Thread(target=self.run_position_task, daemon=True).start()

        self.position_x = 0.0
        self.position_y = 0.0
        self.position_z = 0.0

    def run_position_task(self):
        asyncio.run(self.get_position())

    def get_unique_filename(self, base_name):
        counter = 1
        filename = base_name
        while os.path.exists(filename):
            filename = f"{base_name}_{counter}"
            counter += 1
        return filename

    def calculate_fps(self):
        current_time = time.time()
        self.frame_times.append(current_time)
        if len(self.frame_times) > self.fps_window_size:
            self.frame_times = self.frame_times[-self.fps_window_size:]

        if len(self.frame_times) > 1:
            time_diff = self.frame_times[-1] - self.frame_times[0]
            if time_diff > 0:
                return (len(self.frame_times) - 1) / time_diff
        return 0

    async def get_position(self):
        drone = System()
        await drone.connect(system_address="udp://:14540")

        self.get_logger().info("Waiting for drone to connect...")

        async for state in drone.core.connection_state():
            if state.is_connected:
                self.get_logger().info("Drone connected!")
                break

        async for odometry in drone.telemetry.odometry():
            self.position_x = odometry.position_body.x_m
            self.position_y = odometry.position_body.y_m
            self.position_z = odometry.position_body.z_m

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

        fps = self.calculate_fps()
        latency = time.time() - start_infer_time

        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f"Total People: {human_count}", (10, 60),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.7, (0, 0, 255), 2)

        cv2.putText(frame, f"X: {self.position_x:.2f} Y: {self.position_y:.2f} Z: {self.position_z:.2f}", (10, 90),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.7, (255, 0, 0), 2)

        cv2.putText(frame, f"Latency: {latency:.4f}s", (10, 120),
                    cv2.FONT_HERSHEY_TRIPLEX, 0.7, (255, 0, 0), 2)
        #cv2.putText(frame, f"Human Position (X): {12}m", (10, 150),cv2.FONT_HERSHEY_TRIPLEX, 0.7, (0, 255, 0), 2)

        frame_filename = os.path.join(self.frame_dir, f"frame_{self.frame_count:04d}.png")
        cv2.imwrite(frame_filename, frame)

        cv2.imshow("Human Detection", frame)
        cv2.waitKey(1)

        self.log_data(human_count, fps, latency, detections)

    def log_data(self, human_count, fps, latency, detections):
        if len(detections) == 0:
            self.csv_writer.writerow([self.frame_count, "", f"{latency:.4f}", f"{fps:.2f}", human_count, self.position_x, self.position_y, self.position_z])
        else:
            for detection in detections:
                confidence = detection[4]
                self.csv_writer.writerow([self.frame_count, f"{confidence:.2f}", f"{latency:.4f}", f"{fps:.2f}", human_count, self.position_x, self.position_y, self.position_z])

    def run(self):
        rclpy.spin(self)

        self.log_file.close()
        cv2.destroyAllWindows()

        self.get_logger().info(f"Detection completed. CSV saved to {self.csv_file}")
        self.get_logger().info(f"Frames saved to {self.frame_dir}")

def main(args=None):
    rclpy.init()

    parser = argparse.ArgumentParser(description="Human Detection using YOLOv8 and Drone Position Logging")
    parser.add_argument('--input', type=str, required=True, help="Input source (ROS topic or camera path)")
    parser.add_argument('--model', type=str, default='yolov8n.pt', help="Path to YOLOv8 model file")
    parser.add_argument('--csv_name', type=str, default='detection_log', help="Base name for CSV and frame output")

    args = parser.parse_args()

    detector = HumanDetector(args.input, args.model, args.csv_name)
    detector.run()

    rclpy.shutdown()

if __name__ == '__main__':
    main()