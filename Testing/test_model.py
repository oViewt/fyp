import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import json
import urllib.request

# 1. Load the pre-trained EfficientNet-B0 model
print("[INFO] Loading EfficientNet-B0...")
model = models.efficientnet_b0(weights="DEFAULT")
model.eval() # Set model to evaluation mode (important for inference)

# 2. Define the exact same transformations used during the model's original training
# EfficientNet-B0 expects images to be 224x224 and normalized with specific ImageNet values
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 3. Load ImageNet labels (mapping from ID to human-readable names)
print("[INFO] Downloading ImageNet labels...")
url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
labels = urllib.request.urlopen(url).read().decode("utf-8").split("\n")

# 4. A function to predict a single image
def predict_image(image_path):
    print(f"[INFO] Processing image: {image_path}")
    
    # Load and preprocess the image
    img = Image.open(image_path)
    
    # Check if image has alpha channel (RGBA), convert to RGB if true
    if img.mode != 'RGB':
        img = img.convert('RGB')
        
    img_tensor = preprocess(img)
    
    # PyTorch expects a batch, so we add a dummy batch dimension: [1, 3, 224, 224]
    input_batch = img_tensor.unsqueeze(0)
    
    # Perform inference without calculating gradients (saves memory & time)
    with torch.no_grad():
        output = model(input_batch)
    
    # Get the index of the highest probability
    _, predicted_idx = torch.max(output, 1)
    predicted_label = labels[predicted_idx.item()]
    
    # Calculate confidence percentage
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    confidence = probabilities[predicted_idx.item()].item() * 100
    
    return predicted_label, confidence

# --- Testing the function ---
if __name__ == "__main__":
    # TODO: Put a path to a real image on your computer here
    # Example: test_img_path = "/Users/oscxr/Desktop/my_burger.jpg"
    test_img_path = "/Users/oscxr/Downloads/download.jpeg" 
    
    try:
        label, conf = predict_image(test_img_path)
        print("="*40)
        print(f"Prediction : {label}")
        print(f"Confidence : {conf:.2f}%")
        print("="*40)
    except FileNotFoundError:
        print(f"[ERROR] Could not find image at {test_img_path}. Please check the path.")