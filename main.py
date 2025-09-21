import time
import cv2
import subprocess
import argparse
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector
from ultralytics import YOLO
import os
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
                faces = face_cascade.detectMultiScale(person_roi_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
                
                face_box = None
                if len(faces) > 0:
                    fx, fy, fw, fh = faces[0]
                    face_box = [x1 + fx, y1 + fy, x1 + fx + fw, y1 + fy + fh]

                detected_objects.append({'person_box': person_box, 'face_box': face_box})
                
    cap.release()
    return detected_objects


def detect_scenes(video_path):
    from scenedetect import open_video
    video = open_video(video_path)
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector())
    scene_manager.detect_scenes(video)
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

def decide_cropping_strategy(scene_analysis, frame_height):
    num_people = len(scene_analysis)
    if num_people == 0:
        return 'LETTERBOX', None
    if num_people == 1:
        target_box = scene_analysis[0]['face_box'] or scene_analysis[0]['person_box']
        return 'TRACK', target_box
    person_boxes = [obj['person_box'] for obj in scene_analysis]
    group_box = get_enclosing_box(person_boxes)
    group_width = group_box[2] - group_box[0]
    max_width_for_crop = frame_height * ASPECT_RATIO
    if group_width < max_width_for_crop:
        return 'TRACK', group_box
    else:
        return 'LETTERBOX', None

def calculate_crop_box(target_box, frame_width, frame_height):
    target_center_x = (target_box[0] + target_box[2]) / 2
    crop_height = frame_height
    crop_width = int(crop_height * ASPECT_RATIO)
    x1 = int(target_center_x - crop_width / 2)
    y1 = 0
    x2 = int(target_center_x + crop_width / 2)
    y2 = frame_height
    if x1 < 0:
        x1 = 0
        x2 = crop_width
    if x2 > frame_width:
        x2 = frame_width
        x1 = frame_width - crop_width
    return x1, y1, x2, y2

def get_video_resolution(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video file {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return width, height

def parse_time_to_seconds(time_str):
    """Convert time string to seconds. Accepts HH:MM:SS format or plain seconds."""
    if not time_str:
        return None
    
    if ':' in time_str:
        parts = time_str.split(':')
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        elif len(parts) == 2:
            minutes, seconds = parts
            return int(minutes) * 60 + float(seconds)
    else:
        return float(time_str)

def get_global_strategy(scenes_analysis):
    """Determine the best global strategy for the entire video."""
    track_count = sum(1 for scene in scenes_analysis if scene['strategy'] == 'TRACK')
    letterbox_count = len(scenes_analysis) - track_count
    
    if track_count > letterbox_count:
        # Find the most common crop area for TRACK scenes
        track_scenes = [scene for scene in scenes_analysis if scene['strategy'] == 'TRACK']
        if track_scenes:
            # Use the crop box from the longest scene or first scene as representative
            return 'TRACK', track_scenes[0]['target_box']
    
    return 'LETTERBOX', None

def build_ffmpeg_filter(scenes_analysis, original_width, original_height, output_width, output_height):
    """Build FFmpeg video filter based on scene analysis."""
    global_strategy, global_target_box = get_global_strategy(scenes_analysis)
    
    if global_strategy == 'TRACK' and global_target_box:
        crop_box = calculate_crop_box(global_target_box, original_width, original_height)
        x1, y1, x2, y2 = crop_box
        crop_width = x2 - x1
        crop_height = y2 - y1
        
        filter_str = f"crop={crop_width}:{crop_height}:{x1}:{y1},scale={output_width}:{output_height}"
    else:
        # LETTERBOX strategy
        scale_factor = output_width / original_width
        scaled_height = int(original_height * scale_factor)
        pad_height = output_height - scaled_height
        pad_top = pad_height // 2
        
        filter_str = f"scale={output_width}:{scaled_height},pad={output_width}:{output_height}:0:{pad_top}:black"
    
    return filter_str

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Smartly crops a horizontal video into a vertical one.")
    parser.add_argument('-i', '--input', type=str, required=True, help="Path to the input video file.")
    parser.add_argument('-o', '--output', type=str, required=True, help="Path to the output video file.")
    parser.add_argument('-s', '--start', type=str, help="Start time in format HH:MM:SS or seconds (e.g., '00:01:30' or '90')")
    parser.add_argument('-e', '--end', type=str, help="End time in format HH:MM:SS or seconds (e.g., '00:03:45' or '225')")
    args = parser.parse_args()

    script_start_time = time.time()

    input_video = args.input
    final_output_video = args.output
    
    # Parse time range arguments
    start_time_seconds = parse_time_to_seconds(args.start)
    end_time_seconds = parse_time_to_seconds(args.end)
    
    # Clean up previous output file if it exists
    if os.path.exists(final_output_video): 
        os.remove(final_output_video)
    
    # Display time range info if specified
    if start_time_seconds is not None or end_time_seconds is not None:
        print(f"🕐 Processing time range: {args.start or 'start'} to {args.end or 'end'}")

    print("🎬 Step 1: Detecting scenes...")
    step_start_time = time.time()
    all_scenes, fps = detect_scenes(input_video)
    step_end_time = time.time()
    
    if not all_scenes:
        print("❌ No scenes were detected. Aborting.")
        exit()
    
    # Filter scenes based on time range if specified
    scenes = []
    for start, end in all_scenes:
        scene_start_sec = start.get_seconds()
        scene_end_sec = end.get_seconds()
        
        # Check if scene overlaps with specified time range
        if start_time_seconds is not None and scene_end_sec < start_time_seconds:
            continue
        if end_time_seconds is not None and scene_start_sec > end_time_seconds:
            continue
            
        # Adjust scene boundaries to time range
        if start_time_seconds is not None and scene_start_sec < start_time_seconds:
            # Create new timecode for adjusted start
            from scenedetect import FrameTimecode
            start = FrameTimecode(start_time_seconds, fps=fps)
        if end_time_seconds is not None and scene_end_sec > end_time_seconds:
            # Create new timecode for adjusted end
            from scenedetect import FrameTimecode
            end = FrameTimecode(end_time_seconds, fps=fps)
            
        scenes.append((start, end))
    
    if not scenes:
        print("❌ No scenes found in the specified time range. Aborting.")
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
            'start_time': start_time,
            'end_time': end_time,
            'analysis': analysis,
            'strategy': strategy,
            'target_box': target_box
        })
    print(scenes_analysis)
    step_end_time = time.time()
    print(f"✅ Scene analysis complete in {step_end_time - step_start_time:.2f}s.")

    print("\n📋 Step 3: Generated Processing Plan")
    for i, scene_data in enumerate(scenes_analysis):
        num_people = len(scene_data['analysis'])
        strategy = scene_data['strategy']
        start_time = scenes[i][0].get_timecode()
        end_time = scenes[i][1].get_timecode()
        print(f"  - Scene {i+1} ({start_time} -> {end_time}): Found {num_people} person(s). Strategy: {strategy}")

    print("\n🎯 Step 4: Determining global processing strategy...")
    global_strategy, global_target_box = get_global_strategy(scenes_analysis)
    print(f"✅ Using global strategy: {global_strategy}")
    
    print("\n✂️ Step 5: Processing video with FFmpeg (maintains perfect audio sync)...")
    step_start_time = time.time()
    
    # Build video filter based on analysis
    video_filter = build_ffmpeg_filter(scenes_analysis, original_width, original_height, OUTPUT_WIDTH, OUTPUT_HEIGHT)
    
    # Build FFmpeg command with time range and audio sync
    ffmpeg_command = ['ffmpeg', '-y']
    
    # Add time range if specified
    if start_time_seconds is not None:
        ffmpeg_command.extend(['-ss', str(start_time_seconds)])
    
    ffmpeg_command.extend(['-i', input_video])
    
    if end_time_seconds is not None and start_time_seconds is not None:
        duration = end_time_seconds - start_time_seconds
        ffmpeg_command.extend(['-t', str(duration)])
    elif end_time_seconds is not None:
        ffmpeg_command.extend(['-t', str(end_time_seconds)])
    
    # Add video processing with filter
    ffmpeg_command.extend([
        '-vf', video_filter,
        '-c:v', 'libx264',
        '-preset', 'fast',
        '-crf', '23',
        '-pix_fmt', 'yuv420p',
        '-c:a', 'aac',
        '-b:a', '192k',
        final_output_video
    ])
    
    try:
        # Run FFmpeg with progress monitoring
        process = subprocess.Popen(
            ffmpeg_command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True
        )
        
        # Monitor progress
        with tqdm(desc="Processing video") as pbar:
            for line in process.stderr:
                if 'time=' in line and 'bitrate=' in line:
                    pbar.set_description("Processing video...")
                    pbar.update(1)
        
        process.wait()
        
        if process.returncode != 0:
            stderr_output = "".join(process.stderr.readlines()) if process.stderr else "Unknown error"
            print("\n❌ FFmpeg processing failed.")
            print("Stderr:", stderr_output)
            exit()
        
        step_end_time = time.time()
        print(f"✅ Video processing complete in {step_end_time - step_start_time:.2f}s.")
        
    except Exception as e:
        print(f"\n❌ Processing failed: {str(e)}")
        exit()

    script_end_time = time.time()
    print(f"\n🎉 All done! Final video saved to {final_output_video}")
    print(f"⏱️  Total execution time: {script_end_time - script_start_time:.2f} seconds.")
