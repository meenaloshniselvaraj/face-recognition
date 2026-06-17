# Python Face Recognition System

This project contains Python scripts for face recognition under two different backends.

---

## 🚀 Option 1: DeepFace (Recommended for Windows - No Compiler Errors)
DeepFace runs on TensorFlow and does not require compiling C++ packages like `dlib`. It is the easiest to set up on Windows.

### 🛠️ Installation
Run this single command in your terminal:
```bash
pip install deepface tf-keras opencv-python
```

### 📷 How to Run

#### A. Compare Static Images:
```bash
python face_recognition_deepface.py <image1_path> <image2_path>
```
*Example:*
```bash
python face_recognition_deepface.py elon_musk.jpg unknown_person.jpg
```

#### B. Real-time Webcam Face Recognition:
1. Create a folder named `known_faces` in this directory.
2. Put images of known people in the folder (e.g. `elon_musk.jpg`).
3. Run the webcam script:
   ```bash
   python face_recognition_deepface_webcam.py
   ```
4. Press **ESC** on your keyboard to close the camera stream.

---

## 🧪 Option 2: Standard `face_recognition` (Uses C++ `dlib`)
This option requires C++ compilers (Visual Studio Build Tools) to install correctly on Windows.

### 🛠️ Installation
1. Install **Visual Studio Build Tools** with the **C++ Desktop Development** workload checked.
2. Install dependencies:
   ```bash
   pip install cmake
   pip install dlib-bin
   pip install face_recognition opencv-python
   ```

### 📷 How to Run

#### A. Compare Static Images:
```bash
python face_recognition_image.py <reference_image> <search_image>
```

#### B. Real-time Webcam Face Recognition:
1. Put reference images in the `known_faces` folder.
2. Run:
   ```bash
   python face_recognition_webcam.py
   ```
3. Press **'q'** to close the camera stream.
