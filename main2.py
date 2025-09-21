
import cv2
import numpy as np
from ultralytics import YOLO
from moviepy import VideoFileClip
import os
import math
from collections import deque
from typing import List, Tuple, Optional

class YOLOVideoCropper:
    """
    Video cropper using YOLO for face detection and tracking.
    Alternative implementation with potentially better performance.
    """

    def __init__(self, target_width: int = 1080, target_height: int = 1920, model_path: str = "yolov8n.pt"):
        """
        Initialize the YOLO-based video cropper.

        Args:
            target_width: Target width for 9:16 aspect ratio
            target_height: Target height for 9:16 aspect ratio  
            model_path: Path to YOLO model file
        """
        self.target_width = target_width
        self.target_height = target_height

        # Initialize YOLO model
        self.model = YOLO(model_path)

        # Smoothing parameters
        self.smoothing_window = 15
        self.position_history = deque(maxlen=self.smoothing_window)
        self.last_valid_position = None

    def detect_faces_yolo(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect faces using YOLO model.

        Args:
            frame: Input frame

        Returns:
            List of face detections as (x, y, width, height, confidence)
        """
        results = self.model(frame, verbose=False)
        faces = []

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Check if detection is a person (class 0 in COCO dataset)
                    if int(box.cls) == 0:  # Person class
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()

                        # Convert to x, y, width, height format
                        x, y = int(x1), int(y1)
                        width, height = int(x2 - x1), int(y2 - y1)

                        faces.append((x, y, width, height, confidence))

        return faces

    def get_best_face(self, faces: List[Tuple[int, int, int, int, float]], frame_shape: Tuple[int, int]) -> Optional[Tuple[int, int, int, int]]:
        """
        Select the best face for cropping based on size and position.

        Args:
            faces: List of detected faces
            frame_shape: Shape of the frame (height, width)

        Returns:
            Best face bounding box or None
        """
        if not faces:
            return None

        frame_height, frame_width = frame_shape
        frame_center_x, frame_center_y = frame_width // 2, frame_height // 2

        best_face = None
        best_score = -1

        for face in faces:
            x, y, width, height, confidence = face

            # Calculate face center
            face_center_x = x + width // 2
            face_center_y = y + height // 2

            # Score based on confidence, size, and center proximity
            size_score = (width * height) / (frame_width * frame_height)
            distance_score = 1 / (1 + math.sqrt((face_center_x - frame_center_x)**2 + (face_center_y - frame_center_y)**2) / frame_width)

            total_score = confidence * 0.4 + size_score * 0.3 + distance_score * 0.3

            if total_score > best_score:
                best_score = total_score
                best_face = (x, y, width, height)

        return best_face

    def smooth_position(self, current_pos: Tuple[int, int], alpha: float = 0.7) -> Tuple[int, int]:
        """
        Apply exponential smoothing to reduce shakiness.

        Args:
            current_pos: Current center position
            alpha: Smoothing factor (0 = no smoothing, 1 = no history)

        Returns:
            Smoothed position
        """
        if self.last_valid_position is None:
            self.last_valid_position = current_pos
            return current_pos

        # Exponential moving average
        smooth_x = alpha * current_pos[0] + (1 - alpha) * self.last_valid_position[0]
        smooth_y = alpha * current_pos[1] + (1 - alpha) * self.last_valid_position[1]

        self.last_valid_position = (int(smooth_x), int(smooth_y))
        return self.last_valid_position

    def calculate_crop_box(self, frame: np.ndarray, face_bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """
        Calculate crop box for 9:16 aspect ratio.

        Args:
            frame: Input frame
            face_bbox: Face bounding box

        Returns:
            Crop coordinates (x1, y1, x2, y2)
        """
        frame_height, frame_width = frame.shape[:2]
        face_x, face_y, face_w, face_h = face_bbox

        # Calculate face center with some upward bias for better framing
        face_center_x = face_x + face_w // 2
        face_center_y = face_y + face_h // 3  # Bias towards upper part of face

        # Apply smoothing
        face_center_x, face_center_y = self.smooth_position((face_center_x, face_center_y))

        # Calculate crop dimensions
        aspect_ratio = self.target_width / self.target_height

        if frame_width / frame_height > aspect_ratio:
            # Crop width
            crop_height = frame_height
            crop_width = int(crop_height * aspect_ratio)
        else:
            # Crop height  
            crop_width = frame_width
            crop_height = int(crop_width / aspect_ratio)

        # Center on face with bounds checking
        crop_x1 = max(0, face_center_x - crop_width // 2)
        crop_y1 = max(0, face_center_y - crop_height // 2)

        # Adjust if crop exceeds frame
        if crop_x1 + crop_width > frame_width:
            crop_x1 = frame_width - crop_width
        if crop_y1 + crop_height > frame_height:
            crop_y1 = frame_height - crop_height

        return crop_x1, crop_y1, crop_x1 + crop_width, crop_y1 + crop_height

    def apply_letterbox(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply letterbox scaling when no face is detected or tracking is not suitable.
        Scales the frame to fit the target dimensions while maintaining aspect ratio.

        Args:
            frame: Input frame

        Returns:
            Letterboxed frame with target dimensions
        """
        frame_height, frame_width = frame.shape[:2]
        
        # Calculate scale factor to fit width
        scale_factor = self.target_width / frame_width
        scaled_height = int(frame_height * scale_factor)
        scaled_frame = cv2.resize(frame, (self.target_width, scaled_height))
        
        # Create output frame with black padding
        output_frame = np.zeros((self.target_height, self.target_width, 3), dtype=np.uint8)
        y_offset = (self.target_height - scaled_height) // 2
        output_frame[y_offset:y_offset + scaled_height, :] = scaled_frame
        
        return output_frame

    def process_video(self, input_path: str, output_path: str) -> bool:
        """
        Process video with YOLO-based face tracking.

        Args:
            input_path: Input video path
            output_path: Output video path

        Returns:
            Success status
        """
        try:
            print(f"Processing video with YOLO: {input_path}")

            # Open video
            cap = cv2.VideoCapture(input_path)
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            crop_coordinates = []
            frame_idx = 0

            print(f"Analyzing {frame_count} frames at {fps} FPS...")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Detect faces
                faces = self.detect_faces_yolo(frame)
                best_face = self.get_best_face(faces, frame.shape[:2])

                if best_face:
                    crop_box = self.calculate_crop_box(frame, best_face)
                    crop_coordinates.append(('TRACK', crop_box))
                else:
                    # Use letterbox strategy when no face is detected
                    crop_coordinates.append(('LETTERBOX', None))
                frame_idx += 1

                if frame_idx % 50 == 0:
                    print(f"Processed {frame_idx}/{frame_count} frames")

            cap.release()

            # Apply cropping and letterboxing frame by frame
            print("Applying processing strategy and generating output...")
            
            # Re-open video for processing
            cap = cv2.VideoCapture(input_path)
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            
            # Prepare output video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            temp_video_path = output_path.replace('.mp4', '_temp.mp4')
            out = cv2.VideoWriter(temp_video_path, fourcc, fps, (self.target_width, self.target_height))
            
            frame_idx = 0
            print(f"Processing {len(crop_coordinates)} frames...")
            
            while frame_idx < len(crop_coordinates):
                ret, frame = cap.read()
                if not ret:
                    break
                
                strategy, crop_data = crop_coordinates[frame_idx]
                
                if strategy == 'TRACK' and crop_data:
                    # Apply cropping
                    x1, y1, x2, y2 = crop_data
                    cropped_frame = frame[y1:y2, x1:x2]
                    output_frame = cv2.resize(cropped_frame, (self.target_width, self.target_height))
                else:
                    # Apply letterbox
                    output_frame = self.apply_letterbox(frame)
                
                out.write(output_frame)
                frame_idx += 1
                
                if frame_idx % 50 == 0:
                    print(f"Applied processing to {frame_idx}/{len(crop_coordinates)} frames")
            
            cap.release()
            out.release()
            
            # Add audio back using MoviePy
            print("Adding audio track...")
            video_clip = VideoFileClip(temp_video_path)
            original_clip = VideoFileClip(input_path)
            
            final_clip = video_clip.with_audio(original_clip.audio)
            final_clip.write_videofile(
                output_path,
                codec='libx264',
                audio_codec='aac',
                temp_audiofile='temp-audio.m4a',
                remove_temp=True
            )
            
            video_clip.close()
            original_clip.close()
            final_clip.close()
            
            # Clean up temp file
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)

            print("YOLO-based video processing completed!")
            return True

        except Exception as e:
            print(f"Error in YOLO processing: {str(e)}")
            return False

# Example usage
if __name__ == "__main__":
    cropper = YOLOVideoCropper()
    success = cropper.process_video("13.mp4", "output_yolo.mp4")

    if success:
        print("Video successfully processed with YOLO!")
