import face_recognition
import cv2
import os
import sys

def recognize_faces_in_image(known_image_path, unknown_image_path, output_image_path="output.jpg"):
    # Check if files exist
    if not os.path.exists(known_image_path):
        print(f"Error: Known image path '{known_image_path}' does not exist.")
        return
    if not os.path.exists(unknown_image_path):
        print(f"Error: Unknown image path '{unknown_image_path}' does not exist.")
        return

    print("Loading images...")
    # Load the known image and get its face encoding
    known_image = face_recognition.load_image_file(known_image_path)
    known_encodings = face_recognition.face_encodings(known_image)
    
    if len(known_encodings) == 0:
        print("Error: No faces found in the known reference image.")
        return
    
    known_face_encoding = known_encodings[0]
    known_name = os.path.splitext(os.path.basename(known_image_path))[0]

    # Load the unknown image to find faces in it
    unknown_image = face_recognition.load_image_file(unknown_image_path)
    
    # Find all the faces and face encodings in the unknown image
    face_locations = face_recognition.face_locations(unknown_image)
    face_encodings = face_recognition.face_encodings(unknown_image, face_locations)

    # Convert the image to BGR color (OpenCV uses BGR, face_recognition uses RGB)
    # We will use OpenCV to draw on the image and save it
    cv_image = cv2.imread(unknown_image_path)

    print(f"Found {len(face_locations)} face(s) in the unknown image. Comparing...")

    # Loop through each face found in the unknown image
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # See if the face is a match for the known face(s)
        matches = face_recognition.compare_faces([known_face_encoding], face_encoding, tolerance=0.6)
        name = "Unknown"

        # If a match was found in known_face_encodings, use the first one.
        if True in matches:
            name = known_name

        # Draw a box around the face
        cv2.rectangle(cv_image, (left, top), (right, bottom), (0, 255, 0), 2)

        # Draw a label with a name below the face
        cv2.rectangle(cv_image, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(cv_image, name, (left + 6, bottom - 6), font, 0.8, (0, 0, 0), 1)

    # Save the resulting image
    cv2.imwrite(output_image_path, cv_image)
    print(f"Result saved to {output_image_path}")

    # Display the image (optional, press any key to close)
    print("Displaying result window. Press any key to close it...")
    cv2.imshow("Face Recognition Result", cv_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Example usage:
    # Place two images in your folder, e.g., 'elon.jpg' (known reference) and 'group_photo.jpg' (image to search)
    if len(sys.argv) < 3:
        print("\nUsage: python face_recognition_image.py <known_person_image_path> <unknown_image_path>")
        print("Example: python face_recognition_image.py person1.jpg group_photo.jpg\n")
    else:
        recognize_faces_in_image(sys.argv[1], sys.argv[2])
