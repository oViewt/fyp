# Integrated Image Recognition for Meal Calorie System
*(Also known as the Malaysian Food Recognition & Calorie Estimation System)*

## Overview
This project is an AI-driven web application designed to automatically recognise Malaysian food from uploaded images and estimate their nutritional value (Calories, Carbohydrates, Protein, and Fat). It was developed as a Final Year Project (FYP) to address the lack of localised Southeast Asian food support in generic calorie-tracking applications.

The system utilizes a modern **3-Tier Architecture**:
1. **Frontend:** HTML, CSS, JavaScript
2. **Backend API:** FastAPI (Python)
3. **Machine Learning & Data:** PyTorch (EfficientNet-B0) and a local SQLite Database (`malaysia_food.db`)

## Features
- **Instant Food Recognition:** Upload an image via drag-and-drop or file selection to instantly identify the food.
- **Localised Database:** Highly accurate nutritional breakdowns specific to Malaysian cuisine.
- **Confidence Scoring:** Displays an AI confidence bar. Rejects non-food or blurry images if the confidence score is below the accepted threshold.
- **Responsive UI:** Clean, modern interface that works seamlessly in the browser.

## Project Structure
```text
fyp_web/
│
├── Frontend/           # UI layer (index.html, style.css, app.js)
├── Backend/            # API layer (api.py, FastAPI routing)
├── ML/                 # AI layer (train_model.py, dataset building scripts)
├── Testing/            # Automated and manual test scripts
├── Documentation/      # FYP reports and log sheets
└── malaysia_food.db    # SQLite database containing nutritional info
```

## Prerequisites
To run this project locally, you must have the following installed on your machine:
- **Python 3.8+** (Anaconda environment recommended)
- **pip** (Python package manager)

### Required Python Libraries
- `fastapi`
- `uvicorn`
- `torch`
- `torchvision`
- `Pillow` (PIL)
- `python-multipart` (for handling image uploads in FastAPI)

*(You can install these via terminal: `pip install fastapi uvicorn torch torchvision pillow python-multipart`)*

## How to Run the Application

**Step 1: Start the Backend Server**
1. Open your terminal or Anaconda Prompt.
2. Navigate to the root directory of the project (`cd /Users/oscxr/Downloads/fyp_web`).
3. Start the FastAPI server using Uvicorn by running the following command:
   ```bash
   python -m uvicorn Backend.api:app --reload
   ```
   *(Note: Ensure your terminal is in the root directory so the API can find the `malaysia_food.db` and the `.pth` model weights).*

**Step 2: Open the Frontend**
1. Open your File Explorer / Finder.
2. Navigate to the `Frontend` folder.
3. Double-click `index.html` to open it in your preferred web browser (Chrome, Safari, Edge).
4. The web interface will load, and you can begin uploading images to test the system!

## Acknowledgements
Developed as a Final Year Project prototype. 
Special thanks to the project supervisor for guidance on agile scope management and system architecture design.
