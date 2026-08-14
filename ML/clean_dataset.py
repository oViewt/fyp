import os
from PIL import Image

# set directiory
DATA_DIR = "/Users/oscxr/Downloads/fyp_web/my_malaysia_food"

def clean_corrupted_images(directory):
    corrupted_count = 0
    total_scanned = 0
    
    print(f"[INFO] scanning directory: {directory}")
    
    # os.walk automatically traverses all subdirectories
    for dirpath, _, filenames in os.walk(directory):
        for image_file in filenames:
            
            # required to check only image files
            if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                total_scanned += 1
                image_path = os.path.join(dirpath, image_file)
                
                try:
                    # use PIL to open the image and verify it
                    with Image.open(image_path) as img:
                        img.verify() # this will raise an exception if the image is corrupted
                except Exception as e:
                    # print if the image is corrupted
                    print(f"corrupted image: {image_path} (error: {e})")
                    
                    # delete the corrupted image
                    os.remove(image_path)
                    print(f"image deleted: {image_file}")
                    corrupted_count += 1

    return total_scanned, corrupted_count

if __name__ == "__main__":
    total, corrupted = clean_corrupted_images(DATA_DIR)
    print("\n=========================================")
    print(f"Scan completed for directory: {DATA_DIR}")
    print(f"Total images checked: {total}")
    print(f"Total images deleted: {corrupted}")
    print("=========================================")