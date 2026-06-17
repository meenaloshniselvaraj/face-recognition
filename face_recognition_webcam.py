import face_recognition
import cv2
import numpy as np
import os
import glob

def load_known_faces(known_faces_dir):
    """
    Loads all images from the known_faces directory, extracts their face encodings,
    and returns a list of encodings and their corresponding names.
    """
    known_face_encodings = []
    known_face_names = []

    # Supported image formats
    image_extensions = ('*.jpg', '*.jpeg', '*.png')
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(known_faces_dir, ext)))

    if not image_paths:
        print(f"Warning: No images found in '{known_faces_dir}' folder.")
        print("Please add some images of known people (e.g. 'elon_musk.jpg') to recognize them.")
        return known_face_encodings, known_face_names

    print(f"Loading and encoding {len(image_paths)} reference face(s)...")
    for img_path in image_paths:
        try:
            # Name of the person is the filename without extension
            name = os.path.splitext(os.path.basename(img_path))[0].replace('_', ' ').title()
            
            # Load image and get encoding
            image = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(image)
            
            if len(encodings) > 0:
                known_face_encodings.append(encodings[0])
                known_face_names.append(name)
                print(f"  Successfully loaded reference: {name}")
            else:
                print(f"  Warning: No face found in {img_path}. Skipped.")
        except Exception as e:
            print(f"  Error loading {img_path}: {e}")

    return known_face_encodings, known_face_names

def run_webcam_face_recognition():
    # Folder to store known faces
    known_faces_dir = "known_faces"
    if not os.path.exists(known_faces_dir):
        os.makedirs(known_faces_dir)
        print(f"Created '{known_faces_dir}' folder. Put images of known people inside it.")

    # Load known faces
    known_face_encodings, known_face_names = load_known_faces(known_faces_dir)

    # Initialize webcam (0 is usually the default built-in camera)
    print("Initializing webcam...")
    video_capture = cv2.VideoCapture(0)

    if not video_capture.isOpened():
        print("Error: Could not access the webcam.")
        return

    # Initialize some variables
    face_locations = []
    face_encodings = []
    face_names = []
    process_this_frame = True

    print("\n=== Face Recognition System Started ===")
    print("Press 'q' in the camera window to quit.\n")

    while True:
        # Grab a single frame of video
        ret, frame = video_capture.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Only process every other frame of video to save time/CPU
        if process_this_frame:
            # Resize frame of video to 1/4 size for faster face recognition processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

            # Convert the image from BGR color (OpenCV) to RGB color (face_recognition)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            # Find all the faces and face encodings in the current frame of video
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            face_names = []
            for face_encoding in face_encodings:
                name = "Unknown"

                # Check if there are any known faces loaded
                if known_face_encodings:
                    # See if the face is a match for the known face(s)
                    matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
                    
                    # Or instead, use the known face with the smallest distance to the new face
                    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                    best_match_index = np.argmin(face_distances)
                    
                    if matches[best_match_index]:
                        name = known_face_names[best_match_index]

                face_names.append(name)

        process_this_frame = not process_this_frame

        # Display the results
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            # Scale back up face locations since the frame we processed was scaled to 1/4 size
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # Draw a box around the face
            # Use Green (0, 255, 0) for recognized known faces, and Red (0, 0, 255) for Unknown
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

            # Draw a label with a name below the face
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.8, (255, 255, 255), 1)

        # Display the resulting image
        cv2.imshow('Real-time Face Recognition', frame)

        # Hit 'q' on the keyboard to stop!
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release handle to the webcam
    video_capture.release()
    cv2.destroyAllWindows()
    print("Webcam closed. Face recognition stopped.")

if __name__ == "__main__":
    run_webcam_face_recognition()
