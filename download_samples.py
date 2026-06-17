import urllib.request
import os

def download_file(url, filepath):
    print(f"Downloading to '{filepath}' from:\n  {url}")
    try:
        # User-Agent header helps avoid 403 Forbidden errors from Wikimedia/GitHub
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        )
        with urllib.request.urlopen(req) as response:
            with open(filepath, 'wb') as out_file:
                out_file.write(response.read())
        print(f"  [Success] Saved to {filepath}\n")
    except Exception as e:
        print(f"  [Failed] Could not download: {e}\n")

if __name__ == "__main__":
    known_faces_dir = "known_faces"
    
    # Create the folder if it doesn't exist
    if not os.path.exists(known_faces_dir):
        os.makedirs(known_faces_dir)

    # Dataset map (Name: Image URL)
    dataset = {
        "barack_obama": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/tests/test_images/obama.jpg",
        "joe_biden": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/tests/test_images/biden.jpg",
        "elon_musk": "https://upload.wikimedia.org/wikipedia/commons/e/ed/Elon_Musk_Royal_Society.jpg",
        "bill_gates": "https://upload.wikimedia.org/wikipedia/commons/a/a8/Bill_Gates_2017_%28cropped%29.jpg",
        "mark_zuckerberg": "https://upload.wikimedia.org/wikipedia/commons/1/18/Mark_Zuckerberg_F8_2019_Keynote_%28cropped_2%29.jpg",
        "jeff_bezos": "https://upload.wikimedia.org/wikipedia/commons/6/6c/Jeff_Bezos_at_LACMA_Art%2BFilm_Gala_2021_%28cropped%29.jpg",
        "donald_trump": "https://upload.wikimedia.org/wikipedia/commons/b/b4/Donald_Trump_official_portrait_2017_%28cropped%29.jpg",
        "albert_einstein": "https://upload.wikimedia.org/wikipedia/commons/0/01/Albert_Einstein_1921_portrait_Pach_Brothers.jpg"
    }

    print("=== Populating Face Recognition Dataset ===\n")
    for name, url in dataset.items():
        # Save extension (.jpg / .png)
        ext = ".jpg" if "png" not in url else ".png"
        filepath = os.path.join(known_faces_dir, f"{name}{ext}")
        
        # Also save a copy in root folder for general comparison tests
        if name in ["barack_obama", "joe_biden"]:
            root_filepath = f"{name}{ext}"
            download_file(url, root_filepath)
            
        download_file(url, filepath)

    print("===========================================")
    print(f"Dataset successfully created inside the '{known_faces_dir}' folder!")
    print("You can now run 'python face_recognition_deepface_webcam.py' to test it.")
