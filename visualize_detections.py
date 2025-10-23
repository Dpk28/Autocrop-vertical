import cv2
import argparse
from ultralytics import YOLO
import numpy as np

# Load the YOLO model
model = YOLO('yolo12n.pt')

# Initialize DNN-based face detector (more reliable than Haar Cascade)
face_net = cv2.dnn.readNetFromCaffe(
    'deploy.prototxt',
    'res10_300x300_ssd_iter_140000.caffemodel'
)
FACE_CONFIDENCE_THRESHOLD = 0.5

def visualize_detections(video_path, start_time=None, end_time=None):
    """
    Visualizes person and face detections on video in real-time.
    Shows bounding boxes for detected persons (green) and faces (blue).
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    # Set start position if specified
    if start_time:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)

    frame_delay = int(1000 / fps)  # Delay in ms for real-time playback

    print("Controls:")
    print("  - Press 'q' to quit")
    print("  - Press 'space' to pause/resume")
    print("  - Press 's' to step frame-by-frame (when paused)")

    paused = False
    frame_count = 0

    while cap.isOpened():
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break

            # Check if we've exceeded the end time
            if end_time:
                current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if current_time > end_time:
                    break

            # Run YOLO detection
            results = model([frame], verbose=False)

            # Process detections
            person_count = 0
            face_count = 0

            for result in results:
                boxes = result.boxes
                for box in boxes:
                    if box.cls[0] == 0:  # Person class
                        person_count += 1
                        x1, y1, x2, y2 = [int(i) for i in box.xyxy[0]]

                        # Draw person bounding box (green)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f'Person {person_count}', (x1, y1 - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                        # Detect face within person box using DNN
                        person_roi = frame[y1:y2, x1:x2]
                        roi_h, roi_w = person_roi.shape[:2]

                        if roi_h > 0 and roi_w > 0:
                            # Create blob from person ROI
                            blob = cv2.dnn.blobFromImage(person_roi, 1.0, (300, 300),
                                                        (104.0, 177.0, 123.0), swapRB=False, crop=False)
                            face_net.setInput(blob)
                            detections = face_net.forward()

                            # Find the face with highest confidence
                            best_confidence = 0
                            best_face = None

                            for i in range(detections.shape[2]):
                                confidence = detections[0, 0, i, 2]
                                if confidence > FACE_CONFIDENCE_THRESHOLD and confidence > best_confidence:
                                    best_confidence = confidence
                                    box = detections[0, 0, i, 3:7] * np.array([roi_w, roi_h, roi_w, roi_h])
                                    best_face = box.astype("int")

                            if best_face is not None:
                                face_count += 1
                                fx1, fy1, fx2, fy2 = best_face
                                # Clamp to ROI boundaries
                                fx1, fy1 = max(0, fx1), max(0, fy1)
                                fx2, fy2 = min(roi_w, fx2), min(roi_h, fy2)

                                face_x1 = x1 + fx1
                                face_y1 = y1 + fy1
                                face_x2 = x1 + fx2
                                face_y2 = y1 + fy2

                                # Draw face bounding box (blue)
                                cv2.rectangle(frame, (face_x1, face_y1), (face_x2, face_y2), (255, 0, 0), 2)

                                # Display confidence score
                                cv2.putText(frame, f'Face {best_confidence:.2f}', (face_x1, face_y1 - 10),
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            # Add info text
            current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            info_text = [
                f"Frame: {frame_count}",
                f"Time: {current_time:.2f}s",
                f"Persons: {person_count}",
                f"Faces: {face_count}"
            ]

            y_offset = 30
            for text in info_text:
                cv2.putText(frame, text, (10, y_offset),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, text, (10, y_offset),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
                y_offset += 30

            frame_count += 1

        # Display the frame
        cv2.imshow('Detection Visualization', frame)

        # Handle key presses
        key = cv2.waitKey(frame_delay if not paused else 0) & 0xFF

        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
            print("Paused" if paused else "Resumed")
        elif key == ord('s') and paused:
            # Step one frame forward
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nProcessed {frame_count} frames")

def time_to_seconds(time_str):
    if ':' in time_str:
        parts = time_str.split(':')
        if len(parts) == 3:
            h, m, s = map(float, parts)
            return h * 3600 + m * 60 + s
        elif len(parts) == 2:
            m, s = map(float, parts)
            return m * 60 + s
    return float(time_str)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Visualize person and face detections on video in real-time.")
    parser.add_argument('-i', '--input', type=str, required=True, help="Path to the input video file.")
    parser.add_argument('-s', '--start', type=str, help="Start time (format: HH:MM:SS or seconds)")
    parser.add_argument('-e', '--end', type=str, help="End time (format: HH:MM:SS or seconds)")
    args = parser.parse_args()

    start_seconds = time_to_seconds(args.start) if args.start else None
    end_seconds = time_to_seconds(args.end) if args.end else None

    visualize_detections(args.input, start_seconds, end_seconds)
