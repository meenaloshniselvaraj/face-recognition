import cv2
import os
import sys
try:
    from deepface import DeepFace
except ImportError:
    print("Error: 'deepface' is not installed. Run: pip install deepface tf-keras opencv-python")
    sys.exit(1)

def compare_two_images(img1_path, img2_path):
    """
    Compares two face images using DeepFace and prints if they match.
    """
    if not os.path.exists(img1_path) or not os.path.exists(img2_path):
        print("Error: One or both image paths do not exist.")
        return

    print(f"Comparing '{img1_path}' and '{img2_path}' using DeepFace...")
    try:
        # DeepFace.verify will automatically detect faces, align them, and compute similarity
        result = DeepFace.verify(
            img1_path=img1_path,
            img2_path=img2_path,
            model_name="VGG-Face",        # Options: VGG-Face, FaceNet, OpenFace, DeepFace, ArcFace, etc.
            detector_backend="opencv"     # Options: opencv, retinaface, mtcnn, ssd, mediapipe, yolo
        )

        verified = result["verified"]
        distance = result["distance"]
        threshold = result["threshold"]

        print("\n=== Verification Result ===")
        print(f"Are they the same person?: {verified}")
        print(f"Similarity Distance: {distance:.4f} (Threshold: {threshold})")
        print("===========================")

        # Draw on image
        img1 = cv2.imread(img1_path)
        img2 = cv2.imread(img2_path)
        
        # Show images side-by-side or individually
        cv2.imshow("Image 1", cv2.resize(img1, (400, 400)))
        cv2.imshow("Image 2", cv2.resize(img2, (400, 400)))
        print("Displaying images. Press any key to exit.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("\nUsage: python face_recognition_deepface.py <image1_path> <image2_path>")
        print("Example: python face_recognition_deepface.py elon1.jpg elon2.jpg\n")
    else:
        compare_two_images(sys.argv[1], sys.argv[2])
