import os
import sys
import time
import cv2

try:
    from deepface import DeepFace
except ImportError:
    print("Error: 'deepface' is not installed. Please install it using:")
    print("pip install deepface tf-keras opencv-python pandas")
    sys.exit(1)

def run_deepface_webcam():
    known_faces_dir = "known_faces"
    captured_dir = "captured_photos"
    
    # Create necessary directories
    if not os.path.exists(known_faces_dir):
        os.makedirs(known_faces_dir)
        print(f"Created '{known_faces_dir}' folder. Put reference images there.")
        
    if not os.path.exists(captured_dir):
        os.makedirs(captured_dir)
        print(f"Created '{captured_dir}' folder to save recognized faces.")

    # Check if there are known faces
    has_known_faces = len(os.listdir(known_faces_dir)) > 0
    if not has_known_faces:
        print(f"\nWarning: The '{known_faces_dir}' folder is empty.")
        print("Please add some images of known people (e.g. 'obama.jpg') so the script can recognize them.\n")

    print("\n=== DeepFace Custom Webcam Face Recognition ===")
    print("Starting webcam stream...")
    print("Commands:")
    print("  Press 's' to manually save/capture the current frame.")
    print("  Press 'q' to quit.")
    print("Auto-saving recognized faces to 'captured_photos/' (5-second cooldown per person).\n")

    video_capture = cv2.VideoCapture(0)
    if not video_capture.isOpened():
        print("Error: Could not open webcam.")
        return

    # Track last saved timestamp for each person to avoid spamming saves
    last_saved_times = {}
    cooldown_seconds = 5

    # Variable to control processing frequency (process every N frames for speed)
    frame_count = 0
    process_every_n_frames = 5
    
    # Keep track of last detected faces to draw them on skipped frames
    active_faces = []

    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("Failed to capture frame.")
            break

        frame_count += 1
        
        # Make a copy of the raw frame for clean saving (without drawn boxes)
        raw_frame = frame.copy()
        h, w, _ = frame.shape

        # Run face matching every N frames to maintain high video FPS
        if frame_count % process_every_n_frames == 0 or frame_count == 1:
            active_faces = []
            if has_known_faces:
                try:
                    # Run DeepFace.find against the database directory
                    # enforce_detection=False prevents crash if no face is in view
                    results = DeepFace.find(
                        img_path=frame,
                        db_path=known_faces_dir,
                        model_name="VGG-Face",
                        detector_backend="opencv",
                        enforce_detection=False,
                        silent=True
                    )

                    # DeepFace returns a list of DataFrames (one per face)
                    for df in results:
                        if df.shape[0] > 0:
                            # Get the best match (first row in DataFrame)
                            match = df.iloc[0]
                            identity_path = match["identity"]
                            # Clean up the name from path (e.g. 'known_faces\obama.jpg' -> 'Obama')
                            name = os.path.splitext(os.path.basename(identity_path))[0].replace('_', ' ').title()
                            
                            # Get bounding box coordinates
                            x = int(match["source_x"])
                            y = int(match["source_y"])
                            w_box = int(match["source_w"])
                            h_box = int(match["source_h"])
                            
                            active_faces.append({
                                "name": name,
                                "box": (x, y, w_box, h_box)
                            })
                            
                            # Auto-save logic (on recognition)
                            current_time = time.time()
                            if name not in last_saved_times or (current_time - last_saved_times[name]) > cooldown_seconds:
                                # Save clean frame (no overlays)
                                timestamp = time.strftime("%Y%m%d-%H%M%S")
                                filepath = os.path.join(captured_dir, f"{name}_{timestamp}.jpg")
                                cv2.imwrite(filepath, raw_frame)
                                print(f"[Auto-Saved] Recognized {name} and saved photo to {filepath}")
                                last_saved_times[name] = current_time

                except Exception as e:
                    # DeepFace might throw an error if db is empty or has issues
                    pass

        # Draw boxes and labels on the displayed frame
        for face in active_faces:
            name = face["name"]
            x, y, w_box, h_box = face["box"]
            
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
            
            # Draw text banner
            cv2.rectangle(frame, (x, y + h_box - 25), (x + w_box, y + h_box), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, name, (x + 5, y + h_box - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

        # Show the video feed
        cv2.imshow('Real-time Face Recognition (DeepFace)', frame)

        # Capture key presses
        key = cv2.waitKey(1) & 0xFF
        
        # 'q' key to quit
        if key == ord('q'):
            break
            
        # 's' key to manually save
        elif key == ord('s'):
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            # Save the frame with drawings
            filepath_overlay = os.path.join(captured_dir, f"manual_draw_{timestamp}.jpg")
            cv2.imwrite(filepath_overlay, frame)
            
            # Save the raw clean frame
            filepath_clean = os.path.join(captured_dir, f"manual_clean_{timestamp}.jpg")
            cv2.imwrite(filepath_clean, raw_frame)
            
            print(f"[Manual Save] Saved frames to {captured_dir}/")

    video_capture.release()
    cv2.destroyAllWindows()
    print("Stream stopped.")

if __name__ == "__main__":
    run_deepface_webcam()
