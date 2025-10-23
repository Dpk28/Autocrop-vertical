import time
import cv2
import subprocess
import argparse
from ultralytics import YOLO
from scenedetect import detect, ContentDetector
import os
import numpy as np
from tqdm import tqdm
import easyocr

# --- Constants ---
ASPECT_RATIO = 9 / 16
TEXT_COVERAGE_THRESHOLD = 0.03  # 3%text coverage triggers letterbox

# Load the YOLO model once
model = YOLO('yolo12n.pt')

# Initialize DNN-based face detector (more reliable than Haar Cascade)
face_net = cv2.dnn.readNetFromCaffe(
    'deploy.prototxt',
    'res10_300x300_ssd_iter_140000.caffemodel'
)
FACE_CONFIDENCE_THRESHOLD = 0.5

# Initialize EasyOCR reader (supports English by default)
reader = easyocr.Reader(['en'], gpu=True)

def detect_text_coverage(frame):
    """
    Detect text in frame and calculate percentage of frame covered by text.

    Returns:
        Float between 0 and 1 representing percentage of frame covered by text
    """
    try:
        # Get frame dimensions
        frame_height, frame_width = frame.shape[:2]
        frame_area = frame_height * frame_width

        # Use EasyOCR to detect text regions
        # Returns list of (bbox, text, confidence)
        results = reader.readtext(frame)

        # Calculate total area covered by text
        text_area = 0

        for (bbox, text, confidence) in results:
            # Only consider boxes with sufficient confidence
            if confidence > 0.3 and text.strip():
                # bbox is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                # Calculate bounding box area
                points = np.array(bbox)
                x_coords = points[:, 0]
                y_coords = points[:, 1]
                width = np.max(x_coords) - np.min(x_coords)
                height = np.max(y_coords) - np.min(y_coords)
                text_area += width * height

        # Return text coverage as percentage
        coverage = text_area / frame_area if frame_area > 0 else 0
        return coverage

    except Exception as e:
        print(f"⚠️ Text detection failed: {e}")
        return 0.0

def analyze_scene_content(video_path, scene_start_time, scene_end_time):
    """
    Analyzes the middle frame of a scene to detect people, faces, and text.

    Returns:
        Dict containing detected_objects list and text_coverage float
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return {'detected_objects': [], 'text_coverage': 0.0}

    start_frame = scene_start_time.get_frames()
    end_frame = scene_end_time.get_frames()
    middle_frame_number = int(start_frame + (end_frame - start_frame) / 2)

    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame_number)

    ret, frame = cap.read()
    if not ret:
        cap.release()
        return {'detected_objects': [], 'text_coverage': 0.0}

    # Detect people and faces
    results = model([frame], verbose=False)

    detected_objects = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            if box.cls[0] == 0:
                x1, y1, x2, y2 = [int(i) for i in box.xyxy[0]]
                person_box = [x1, y1, x2, y2]

                # Extract person ROI and detect face using DNN
                person_roi = frame[y1:y2, x1:x2]
                roi_h, roi_w = person_roi.shape[:2]

                face_box = None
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
                            face_detection_box = detections[0, 0, i, 3:7] * np.array([roi_w, roi_h, roi_w, roi_h])
                            best_face = face_detection_box.astype("int")

                    if best_face is not None:
                        fx1, fy1, fx2, fy2 = best_face
                        # Clamp to ROI boundaries
                        fx1, fy1 = max(0, fx1), max(0, fy1)
                        fx2, fy2 = min(roi_w, fx2), min(roi_h, fy2)
                        # Convert to absolute coordinates in the full frame
                        face_box = [x1 + fx1, y1 + fy1, x1 + fx2, y1 + fy2]

                detected_objects.append({'person_box': person_box, 'face_box': face_box})

    # Detect text coverage
    text_coverage = detect_text_coverage(frame)

    cap.release()
    return {'detected_objects': detected_objects, 'text_coverage': text_coverage}


def detect_scenes(video_path, start_time=None, end_time=None):
    # Use the new detect function
    scene_list = detect(
        video_path, 
        ContentDetector(),
        start_time=start_time,
        end_time=end_time
    )
    
    # Get video FPS using cv2
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    
    return scene_list, fps

def get_enclosing_box(boxes):
    if not boxes:
        return None
    min_x = min(box[0] for box in boxes)
    min_y = min(box[1] for box in boxes)
    max_x = max(box[2] for box in boxes)
    max_y = max(box[3] for box in boxes)
    return [min_x, min_y, max_x, max_y]

def decide_cropping_strategy(scene_analysis, frame_height):
    """
    Decide whether to track people or use letterbox based on scene content.
    Uses letterbox if text coverage > threshold or multiple faces detected or if people don't fit in crop.
    If 1 face detected, crops centered on face; otherwise centers on person/group.
    """
    detected_objects = scene_analysis['detected_objects']
    text_coverage = scene_analysis['text_coverage']

    # If text coverage exceeds threshold, use letterbox to preserve text
    if text_coverage > TEXT_COVERAGE_THRESHOLD:
        print(f"  ℹ️ Text coverage {text_coverage:.1%} exceeds threshold, using LETTERBOX")
        return 'LETTERBOX', None

    num_people = len(detected_objects)
    if num_people == 0:
        return 'LETTERBOX', None

    # Count how many faces are detected
    num_faces = sum(1 for obj in detected_objects if obj['face_box'] is not None)

    # If more than one face detected, use letterbox
    if num_faces > 1:
        return 'LETTERBOX', None

    # If exactly one face detected (regardless of number of people), track that person
    if num_faces == 1:
        # Find the person with the face
        person_with_face = next(obj for obj in detected_objects if obj['face_box'] is not None)
        person_box = person_with_face['person_box']
        face_box = person_with_face['face_box']
        # Use face box as the primary target for cropping (will center on face)
        return 'TRACK', {'person_box': face_box, 'face_box': face_box}

    # No faces detected
    if num_people == 1:
        # Single person, no face - track the person
        person_box = detected_objects[0]['person_box']
        return 'TRACK', {'person_box': person_box, 'face_box': None}

    # Multiple people, no faces - try to track the group
    person_boxes = [obj['person_box'] for obj in detected_objects]
    group_box = get_enclosing_box(person_boxes)
    group_width = group_box[2] - group_box[0]
    max_width_for_crop = frame_height * ASPECT_RATIO
    if group_width < max_width_for_crop:
        return 'TRACK', {'person_box': group_box, 'face_box': None}
    else:
        return 'LETTERBOX', None

def calculate_crop_box(target_data, frame_width, frame_height):
    # target_data is a dict with 'person_box' and 'face_box'
    # or a simple list [x1, y1, x2, y2] for backward compatibility
    if isinstance(target_data, dict):
        target_box = target_data['person_box']
        face_box = target_data.get('face_box')
    else:
        target_box = target_data
        face_box = None

    # Use face box for horizontal centering if available, otherwise use target box
    if face_box is not None:
        face_x1, face_y1, face_x2, face_y2 = face_box
        center_x = (face_x1 + face_x2) / 2
    else:
        target_x1, target_y1, target_x2, target_y2 = target_box
        center_x = (target_x1 + target_x2) / 2

    # Calculate crop dimensions
    crop_height = frame_height
    crop_width = int(crop_height * ASPECT_RATIO)

    # Center crop on the calculated center
    x1 = int(center_x - crop_width / 2)
    x2 = int(center_x + crop_width / 2)

    # Boundary checks - shift if needed but try to maintain centering
    if x1 < 0:
        x1 = 0
        x2 = crop_width
    elif x2 > frame_width:
        x2 = frame_width
        x1 = frame_width - crop_width

    y1 = 0
    y2 = frame_height

    return x1, y1, x2, y2

def get_video_resolution(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video file {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return width, height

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
    parser = argparse.ArgumentParser(description="Smartly crops a horizontal video into a vertical one.")
    parser.add_argument('-i', '--input', type=str, required=True, help="Path to the input video file.")
    parser.add_argument('-o', '--output', type=str, required=True, help="Path to the output video file.")
    parser.add_argument('-s', '--start', type=str, help="Start time (format: HH:MM:SS or seconds)")
    parser.add_argument('-e', '--end', type=str, help="End time (format: HH:MM:SS or seconds)")
    args = parser.parse_args()

    script_start_time = time.time()

    input_video = args.input
    final_output_video = args.output
    
    # Convert time arguments to seconds
    start_seconds = time_to_seconds(args.start) if args.start else None
    end_seconds = time_to_seconds(args.end) if args.end else None
    
    # Define temporary file paths based on the output name
    base_name = os.path.splitext(final_output_video)[0]
    temp_video_output = f"{base_name}_temp_video.mp4"
    temp_audio_output = f"{base_name}_temp_audio.aac"
    
    # Clean up previous temp files if they exist
    if os.path.exists(temp_video_output): os.remove(temp_video_output)
    if os.path.exists(temp_audio_output): os.remove(temp_audio_output)
    if os.path.exists(final_output_video): os.remove(final_output_video)

    print("🎬 Step 1: Detecting scenes...")
    step_start_time = time.time()
    scenes, fps = detect_scenes(input_video, start_seconds, end_seconds)
    step_end_time = time.time()
    
    if not scenes:
        print("❌ No scenes were detected. Aborting.")
        exit()
    
    print(f"✅ Found {len(scenes)} scenes in {step_end_time - step_start_time:.2f}s. Here is the breakdown:")
    for i, (start, end) in enumerate(scenes):
        print(f"  - Scene {i+1}: {start.get_timecode()} -> {end.get_timecode()}")


    print("\n🧠 Step 2: Analyzing scene content and determining strategy...")
    step_start_time = time.time()
    original_width, original_height = get_video_resolution(input_video)
    
    OUTPUT_HEIGHT = original_height
    OUTPUT_WIDTH = int(OUTPUT_HEIGHT * ASPECT_RATIO)
    if OUTPUT_WIDTH % 2 != 0:
        OUTPUT_WIDTH += 1

    scenes_analysis = []
    for i, (start_time, end_time) in enumerate(tqdm(scenes, desc="Analyzing Scenes")):
        analysis = analyze_scene_content(input_video, start_time, end_time)
        print(analysis)
        strategy, target_box = decide_cropping_strategy(analysis, original_height)
        scenes_analysis.append({
            'start_frame': start_time.get_frames(),
            'end_frame': end_time.get_frames(),
            'analysis': analysis,
            'strategy': strategy,
            'target_box': target_box
        })
    step_end_time = time.time()
    print(f"✅ Scene analysis complete in {step_end_time - step_start_time:.2f}s.")

    print("\n📋 Step 3: Generated Processing Plan")
    for i, scene_data in enumerate(scenes_analysis):
        num_people = len(scene_data['analysis']['detected_objects'])
        text_coverage = scene_data['analysis']['text_coverage']
        strategy = scene_data['strategy']
        start_time = scenes[i][0].get_timecode()
        end_time = scenes[i][1].get_timecode()
        print(f"  - Scene {i+1} ({start_time} -> {end_time}): Found {num_people} person(s), Text: {text_coverage:.1%}. Strategy: {strategy}")

    print("\n✂️ Step 4: Processing video frames...")
    step_start_time = time.time()
    
    command = [
        'ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}', '-pix_fmt', 'bgr24',
        '-r', str(fps), '-i', '-', '-c:v', 'libx264',
        '-preset', 'fast', '-crf', '23', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', '-an', temp_video_output
    ]

    ffmpeg_process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    cap = cv2.VideoCapture(input_video)
    
    # Set start position if specified
    if start_seconds:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000)
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    current_pos_sec = start_seconds or 0
    
    # Calculate how many frames to process
    if end_seconds:
        duration_sec = end_seconds - current_pos_sec
        frames_to_process = int(duration_sec * fps)
    else:
        frames_to_process = total_frames
    
    # Get the starting frame number based on start_seconds
    start_frame_number = int((start_seconds or 0) * fps)
    frame_number = start_frame_number
    current_scene_index = 0
    
    with tqdm(total=frames_to_process, desc="Applying Plan") as pbar:
        frames_processed = 0
        while cap.isOpened() and frames_processed < frames_to_process:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Check if we've exceeded the end time
            if end_seconds:
                current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if current_time > end_seconds:
                    break

            # Find the correct scene for the current frame
            while (current_scene_index < len(scenes_analysis) - 1 and 
                   frame_number >= scenes_analysis[current_scene_index + 1]['start_frame']):
                current_scene_index += 1

            scene_data = scenes_analysis[current_scene_index]
            strategy = scene_data['strategy']
            target_box = scene_data['target_box']

            if strategy == 'TRACK':
                crop_box = calculate_crop_box(target_box, original_width, original_height)
                processed_frame = frame[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]
                output_frame = cv2.resize(processed_frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
            else: # LETTERBOX
                scale_factor = OUTPUT_WIDTH / original_width
                scaled_height = int(original_height * scale_factor)
                scaled_frame = cv2.resize(frame, (OUTPUT_WIDTH, scaled_height))
                
                # Create blurred background for empty spaces
                blurred_bg = cv2.resize(frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
                blurred_bg = cv2.GaussianBlur(blurred_bg, (101, 101), 0)
                
                # Darken the blurred background
                blurred_bg = (blurred_bg * 0.3).astype(np.uint8)
                
                # Place scaled frame on top of blurred background
                output_frame = blurred_bg.copy()
                y_offset = (OUTPUT_HEIGHT - scaled_height) // 2
                output_frame[y_offset:y_offset + scaled_height, :] = scaled_frame
            
            ffmpeg_process.stdin.write(output_frame.tobytes())
            frame_number += 1
            frames_processed += 1
            pbar.update(1)
    
    ffmpeg_process.stdin.close()
    stderr_output = ffmpeg_process.stderr.read().decode()
    ffmpeg_process.wait()
    cap.release()

    if ffmpeg_process.returncode != 0:
        print("\n❌ FFmpeg frame processing failed.")
        print("Stderr:", stderr_output)
        exit()
    step_end_time = time.time()
    print(f"✅ Video processing complete in {step_end_time - step_start_time:.2f}s.")

    print("\n🔊 Step 5: Extracting original audio...")
    step_start_time = time.time()
    audio_extract_command = ['ffmpeg', '-y']
    if start_seconds:
        audio_extract_command.extend(['-ss', str(start_seconds)])
    audio_extract_command.extend(['-i', input_video])
    if end_seconds:
        duration = end_seconds - (start_seconds or 0)
        audio_extract_command.extend(['-t', str(duration)])
    audio_extract_command.extend(['-vn', '-acodec', 'copy', temp_audio_output])
    try:
        result = subprocess.run(audio_extract_command, check=True, capture_output=True, text=True)
        step_end_time = time.time()
        print(f"✅ Audio extracted in {step_end_time - step_start_time:.2f}s.")
    except subprocess.CalledProcessError as e:
        print("\n⚠️ Audio extraction failed, proceeding without audio.")
        print("FFmpeg stderr:", e.stderr)
        # Create empty audio file to avoid merge errors
        try:
            subprocess.run(['ffmpeg', '-y', '-f', 'lavfi', '-i', 'anullsrc=channel_layout=stereo:sample_rate=48000', '-t', '0.1', '-c:a', 'aac', temp_audio_output], 
                         check=True, capture_output=True)
            print("Created silent audio track as fallback.")
        except subprocess.CalledProcessError:
            print("Could not create fallback audio. Final video will be video-only.")
            temp_audio_output = None

    print("\n✨ Step 6: Merging video and audio...")
    step_start_time = time.time()
    
    if temp_audio_output:
        merge_command = [
            'ffmpeg', '-y', '-i', temp_video_output, '-i', temp_audio_output,
            '-c:v', 'copy', '-c:a', 'aac', '-movflags', '+faststart', final_output_video
        ]
    else:
        # Video only output
        merge_command = [
            'ffmpeg', '-y', '-i', temp_video_output, '-c:v', 'copy', 
            '-movflags', '+faststart', final_output_video
        ]
    
    try:
        subprocess.run(merge_command, check=True, capture_output=True, text=True)
        step_end_time = time.time()
        if temp_audio_output:
            print(f"✅ Final video with audio merged in {step_end_time - step_start_time:.2f}s.")
        else:
            print(f"✅ Final video (video-only) created in {step_end_time - step_start_time:.2f}s.")
    except subprocess.CalledProcessError as e:
        print("\n❌ Final merge failed.")
        print("FFmpeg stderr:", e.stderr)
        exit()

    # Clean up temp files
    os.remove(temp_video_output)
    if temp_audio_output and os.path.exists(temp_audio_output):
        os.remove(temp_audio_output)

    script_end_time = time.time()
    print(f"\n🎉 All done! Final video saved to {final_output_video}")
    print(f"⏱️  Total execution time: {script_end_time - script_start_time:.2f} seconds.")
