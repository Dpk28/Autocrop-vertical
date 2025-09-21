import time
import cv2
import subprocess
import argparse
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector
from ultralytics import YOLO
import os
import numpy as np
from tqdm import tqdm

# --- Constants ---
ASPECT_RATIO = 9 / 16

# Load the YOLO model once
model = YOLO('yolov8n.pt')

# Load the Haar Cascade for face detection once
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def analyze_scene_content(video_path, scene_start_time, scene_end_time):
    """
    Analyzes the middle frame of a scene to detect people and faces.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    
    start_frame = scene_start_time.get_frames()
    end_frame = scene_end_time.get_frames()
    middle_frame_number = int(start_frame + (end_frame - start_frame) / 2)
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame_number)
    
    ret, frame = cap.read()
    if not ret:
        cap.release()
        return []

    results = model([frame], verbose=False)
    
    detected_objects = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            if box.cls[0] == 0:
                x1, y1, x2, y2 = [int(i) for i in box.xyxy[0]]
                person_box = [x1, y1, x2, y2]
                
                person_roi_gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(
                    person_roi_gray, 
                    scaleFactor=1.05,  # More sensitive scaling
                    minNeighbors=3,    # Lower neighbor requirement for better detection
                    minSize=(20, 20),  # Smaller minimum size
                    maxSize=(300, 300), # Maximum size limit
                    flags=cv2.CASCADE_SCALE_IMAGE
                )
                
                face_box = None
                if len(faces) > 0:
                    # If multiple faces, use the largest one (most likely to be the main subject)
                    if len(faces) > 1:
                        areas = [w * h for _, _, w, h in faces]
                        largest_face_idx = areas.index(max(areas))
                        fx, fy, fw, fh = faces[largest_face_idx]
                    else:
                        fx, fy, fw, fh = faces[0]
                    
                    # Convert relative coordinates to absolute frame coordinates
                    face_box = [x1 + fx, y1 + fy, x1 + fx + fw, y1 + fy + fh]

                detected_objects.append({'person_box': person_box, 'face_box': face_box})
                
    cap.release()
    return detected_objects


def detect_scenes(video_path):
    video = open_video(video_path)
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector())
    scene_manager.detect_scenes(video=video)
    scene_list = scene_manager.get_scene_list()
    fps = video.frame_rate
    return scene_list, fps

def get_enclosing_box(boxes):
    if not boxes:
        return None
    min_x = min(box[0] for box in boxes)
    min_y = min(box[1] for box in boxes)
    max_x = max(box[2] for box in boxes)
    max_y = max(box[3] for box in boxes)
    return [min_x, min_y, max_x, max_y]

def get_optimal_target_box(scene_analysis):
    """
    Select the best target box for cropping, prioritizing faces and ensuring full visibility.
    """
    if not scene_analysis:
        return None
    
    # For single person, always prioritize face if detected
    if len(scene_analysis) == 1:
        person_data = scene_analysis[0]
        face_box = person_data['face_box']
        person_box = person_data['person_box']
        
        if face_box:
            # Always use face box for single person - crop calculation will handle boundaries
            return face_box
        else:
            return person_box
    
    # For multiple people, check if we can focus on faces
    faces_detected = [obj for obj in scene_analysis if obj['face_box'] is not None]
    
    if len(faces_detected) == 1:
        # Single face among multiple people - focus on the face
        return faces_detected[0]['face_box']
    elif len(faces_detected) > 1:
        # Multiple faces - create encompassing box around all faces
        face_boxes = [obj['face_box'] for obj in faces_detected]
        return get_enclosing_box(face_boxes)
    else:
        # No faces detected - use person boxes
        person_boxes = [obj['person_box'] for obj in scene_analysis]
        return get_enclosing_box(person_boxes)

def decide_cropping_strategy(scene_analysis, frame_height):
    num_people = len(scene_analysis)
    if num_people == 0:
        return 'LETTERBOX', None
    
    target_box = get_optimal_target_box(scene_analysis)
    if not target_box:
        return 'LETTERBOX', None
    
    # Check if target fits in crop width
    target_width = target_box[2] - target_box[0]
    max_width_for_crop = frame_height * ASPECT_RATIO
    
    if target_width < max_width_for_crop:
        return 'TRACK', target_box
    else:
        return 'LETTERBOX', None

def calculate_crop_box(target_box, frame_width, frame_height):
    """
    Calculate crop box ensuring the target is perfectly centered in the final crop.
    """
    # Calculate target center
    target_center_x = (target_box[0] + target_box[2]) / 2
    
    # Calculate crop dimensions
    crop_height = frame_height
    crop_width = int(crop_height * ASPECT_RATIO)
    
    # Ensure crop width is even for video encoding compatibility
    if crop_width % 2 != 0:
        crop_width += 1
    
    # Calculate ideal crop boundaries centered on target
    half_crop_width = crop_width / 2
    ideal_x1 = target_center_x - half_crop_width
    ideal_x2 = target_center_x + half_crop_width
    
    # Adjust for frame boundaries while keeping target centered
    x1 = ideal_x1
    x2 = ideal_x2
    
    # If crop goes beyond left boundary
    if x1 < 0:
        x1 = 0
        x2 = crop_width
    
    # If crop goes beyond right boundary
    if x2 > frame_width:
        x2 = frame_width
        x1 = frame_width - crop_width
    
    # Ensure we don't go negative after right boundary adjustment
    if x1 < 0:
        x1 = 0
        x2 = min(frame_width, crop_width)
    
    # Final verification: ensure target is fully within crop bounds
    target_left = target_box[0]
    target_right = target_box[2]
    
    # If target extends beyond crop, recenter on target
    if target_left < x1 or target_right > x2:
        # Use target center as absolute priority
        x1 = max(0, target_center_x - half_crop_width)
        x2 = min(frame_width, target_center_x + half_crop_width)
        
        # Adjust if we hit boundaries
        if x2 - x1 < crop_width:
            if x1 == 0:
                x2 = min(frame_width, crop_width)
            elif x2 == frame_width:
                x1 = max(0, frame_width - crop_width)
    
    return int(x1), 0, int(x2), frame_height

def get_video_resolution(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video file {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return width, height

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Smartly crops a horizontal video into a vertical one.")
    parser.add_argument('-i', '--input', type=str, required=True, help="Path to the input video file.")
    parser.add_argument('-o', '--output', type=str, required=True, help="Path to the output video file.")
    parser.add_argument('-s', '--start', type=str, required=True, help="Start time in format HH:MM:SS or seconds.")
    parser.add_argument('-e', '--end', type=str, required=True, help="End time in format HH:MM:SS or seconds.")
    args = parser.parse_args()

    script_start_time = time.time()

    input_video = args.input
    final_output_video = args.output
    start_time = args.start
    end_time = args.end
    
    # Define temporary file paths based on the output name
    base_name = os.path.splitext(final_output_video)[0]
    temp_cropped_input = f"{base_name}_temp_input.mp4"
    temp_video_output = f"{base_name}_temp_video.mp4"
    temp_audio_output = f"{base_name}_temp_audio.aac"
    
    # Clean up previous temp files if they exist
    if os.path.exists(temp_cropped_input): os.remove(temp_cropped_input)
    if os.path.exists(temp_video_output): os.remove(temp_video_output)
    if os.path.exists(temp_audio_output): os.remove(temp_audio_output)
    if os.path.exists(final_output_video): os.remove(final_output_video)

    # Extract the specified time range from the original video
    print(f"🎬 Step 0: Extracting time range {start_time} to {end_time}...")
    step_start_time = time.time()
    extract_command = [
        'ffmpeg', '-y', '-ss', start_time, '-i', input_video, '-to', end_time,
        '-c:v', 'libx264', '-c:a', 'aac', '-avoid_negative_ts', 'make_zero',
        temp_cropped_input
    ]
    try:
        subprocess.run(extract_command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        step_end_time = time.time()
        print(f"✅ Time range extracted in {step_end_time - step_start_time:.2f}s.")
        # Use the extracted video as input for the rest of the processing
        input_video = temp_cropped_input
    except subprocess.CalledProcessError as e:
        print("\n❌ Time range extraction failed.")
        print("Stderr:", e.stderr.decode())
        exit()

    print("🎬 Step 1: Detecting scenes...")
    step_start_time = time.time()
    scenes, fps = detect_scenes(input_video)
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
        num_people = len(scene_data['analysis'])
        strategy = scene_data['strategy']
        start_time = scenes[i][0].get_timecode()
        end_time = scenes[i][1].get_timecode()
        print(f"  - Scene {i+1} ({start_time} -> {end_time}): Found {num_people} person(s). Strategy: {strategy}")

    print("\n✂️ Step 4: Processing video frames...")
    step_start_time = time.time()
    
    command = [
        'ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}', '-pix_fmt', 'bgr24',
        '-r', str(fps), '-i', '-', '-c:v', 'libx264',
        '-preset', 'fast', '-crf', '23', '-an', temp_video_output
    ]

    ffmpeg_process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    cap = cv2.VideoCapture(input_video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    frame_number = 0
    current_scene_index = 0
    
    with tqdm(total=total_frames, desc="Applying Plan") as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if current_scene_index < len(scenes_analysis) - 1 and \
               frame_number >= scenes_analysis[current_scene_index + 1]['start_frame']:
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
                
                # Create blurred background to fill empty space
                blur_background = cv2.resize(frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
                blur_background = cv2.GaussianBlur(blur_background, (151, 151), 0)
                
                # Create output frame with blurred background
                output_frame = blur_background.copy()
                y_offset = (OUTPUT_HEIGHT - scaled_height) // 2
                
                # Place the scaled frame on top of the blurred background
                output_frame[y_offset:y_offset + scaled_height, :] = scaled_frame
            
            ffmpeg_process.stdin.write(output_frame.tobytes())
            frame_number += 1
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

    print("\n🔊 Step 5: Extracting audio from time-cropped video...")
    step_start_time = time.time()
    audio_extract_command = [
        'ffmpeg', '-y', '-i', input_video, '-vn', '-c:a', 'aac', '-b:a', '128k', temp_audio_output
    ]
    try:
        subprocess.run(audio_extract_command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        step_end_time = time.time()
        print(f"✅ Audio extracted in {step_end_time - step_start_time:.2f}s.")
    except subprocess.CalledProcessError as e:
        print("\n❌ Audio extraction failed.")
        print("Stderr:", e.stderr.decode())
        exit()

    print("\n✨ Step 6: Merging video and audio...")
    step_start_time = time.time()
    merge_command = [
        'ffmpeg', '-y', '-i', temp_video_output, '-i', temp_audio_output,
        '-c:v', 'copy', '-c:a', 'copy', final_output_video
    ]
    try:
        subprocess.run(merge_command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        step_end_time = time.time()
        print(f"✅ Final video merged in {step_end_time - step_start_time:.2f}s.")
    except subprocess.CalledProcessError as e:
        print("\n❌ Final merge failed.")
        print("Stderr:", e.stderr.decode())
        exit()

    # Clean up temp files
    os.remove(temp_cropped_input)
    os.remove(temp_video_output)
    os.remove(temp_audio_output)

    script_end_time = time.time()
    print(f"\n🎉 All done! Final video saved to {final_output_video}")
    print(f"⏱️  Total execution time: {script_end_time - script_start_time:.2f} seconds.")