import io
import json
import sqlite3
from typing import Optional
import requests as http_requests
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Malaysian Food Recognition API")

# Allow browsers to read API responses (fixes CORS error)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 1. Load AI model ─────────────────────────────────────────────
def load_my_model():
    print("[System] Loading AI model into memory...")
    model = models.efficientnet_b0(weights=None)
    num_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_features, 11)
    model.load_state_dict(torch.load(
        "my_fyp_model.pth",
        map_location=torch.device('cpu'),
        weights_only=True
    ))
    model.eval()
    print("[System] Model loaded successfully.")
    return model

my_trained_model = load_my_model()

class_names = [
    '00_not_food', 'apam_balik', 'beef_rendang', 'cendol',
    'char_kway_teow', 'laksa', 'mee_goreng_mamak', 'nasi_kerabu',
    'nasi_lemak', 'roti_canai', 'satay'
]

preprocess = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ── 2. SQLite database lookup ────────────────────────────────────
DB_FILE = "malaysia_food.db"

# ── Open Food Facts fallback ─────────────────────────────────────
def get_nutrition_from_off(food_name: str) -> Optional[dict]:
    """
    Tier 2: Query the Open Food Facts API when the local SQLite database
    does not have a matching entry.

    Open Food Facts is a free, open-source food product database with
    over 3 million products. It is used here as a fallback data source
    for any food class not yet stored locally.

    API endpoint: https://world.openfoodfacts.org/api/v2/search
    Returns None if no result is found or the request fails.
    """
    try:
        url = "https://world.openfoodfacts.org/api/v2/search"
        params = {
            "q":          food_name,
            "fields":     "product_name,nutriments,serving_size",
            "page_size":  1,
        }
        headers = {"User-Agent": "MakanAI-FYP/1.0"}
        resp = http_requests.get(url, params=params, headers=headers, timeout=5)
        resp.raise_for_status()
        data = resp.json()

        products = data.get("products", [])
        if not products:
            return None

        p          = products[0]
        nutriments = p.get("nutriments", {})

        # Open Food Facts stores values per 100g
        calories = nutriments.get("energy-kcal_100g") or nutriments.get("energy-kcal", 0)
        carbs    = nutriments.get("carbohydrates_100g", 0)
        protein  = nutriments.get("proteins_100g", 0)
        fat      = nutriments.get("fat_100g", 0)

        print(f"[Open Food Facts] Found: {p.get('product_name', food_name)}")

        return {
            "food_name":    food_name.replace("_", " ").title(),
            "calories":     round(calories),
            "carbs":        round(carbs, 1),
            "protein":      round(protein, 1),
            "fat":          round(fat, 1),
            "serving_size": p.get("serving_size", "per 100g"),
            "desc":         "Nutrition data sourced from Open Food Facts (community database). Values are per 100g.",
            "region":       "—",
            "category":     "—",
            "source":       "Open Food Facts",
        }
    except Exception as e:
        print(f"[Open Food Facts] Request failed: {e}")
        return None

def get_nutrition_from_db(food_key: str) -> dict:
    """
    Two-tier nutrition lookup:
      Tier 1 — Local SQLite database (fast, curated, Malaysian-specific)
      Tier 2 — Open Food Facts API (fallback for foods not in local DB)
    """
    # ── Tier 1: local SQLite ──────────────────────────────────────
    try:
        conn   = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT food_name, calories, carbs, protein, fat,
                   serving_size, description, region, category
            FROM foods
            WHERE food_key = ?
        """, (food_key,))
        row = cursor.fetchone()
        conn.close()

        if row:
            print(f"[SQLite] Found: {row[0]}")
            return {
                "food_name":    row[0],
                "calories":     row[1],
                "carbs":        row[2],
                "protein":      row[3],
                "fat":          row[4],
                "serving_size": row[5],
                "desc":         row[6],
                "region":       row[7],
                "category":     row[8],
                "source":       "Local Database",
            }
    except Exception as e:
        print(f"[DB Warning] SQLite query failed: {e}")

    # ── Tier 2: Open Food Facts API fallback ─────────────────────
    print(f"[SQLite] '{food_key}' not in local DB — trying Open Food Facts...")
    off_result = get_nutrition_from_off(food_key)
    if off_result:
        return off_result

    # ── Final fallback: no data available ────────────────────────
    print(f"[Lookup] No nutrition data found for: {food_key}")
    return {
        "food_name":    food_key.replace("_", " ").title(),
        "calories":     0,
        "carbs":        0,
        "protein":      0,
        "fat":          0,
        "serving_size": "—",
        "desc":         "Nutrition data not available for this item.",
        "region":       "—",
        "category":     "—",
        "source":       "unavailable",
    }

# Not-food fallback (not stored in the foods table)
NOT_FOOD_RESPONSE = {
    "food_name":    "Not Food",
    "calories":     0,
    "carbs":        0,
    "protein":      0,
    "fat":          0,
    "serving_size": "—",
    "desc":         "The image does not appear to contain a recognised Malaysian food item. Please try a clearer photo of one of the 10 supported dishes.",
    "region":       "—",
    "category":     "—",
}

# ── 3. API endpoint ──────────────────────────────────────────────
@app.post("/predict")
async def predict_food(file: UploadFile = File(...)):
    # Read and preprocess image
    image_data = await file.read()
    img        = Image.open(io.BytesIO(image_data)).convert('RGB')
    img_tensor = preprocess(img)
    input_batch = img_tensor.unsqueeze(0)

    # Run inference
    with torch.no_grad():
        output = my_trained_model(input_batch)

    # Get confidence and predicted class
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    confidence, predicted_idx = torch.max(probabilities, 0)
    raw_label  = class_names[predicted_idx.item()]
    conf_value = round(confidence.item() * 100, 2)

    # ── Confidence threshold ──────────────────────────────────────
    # If the model's best prediction is below 50%, it is not confident
    # enough to be considered a valid food identification.
    # Treat it as "not food" regardless of the predicted class.
    # This handles the closed-world assumption problem where the model
    # is forced to pick a class even for completely unrelated images.
    CONFIDENCE_THRESHOLD = 50.0

    if raw_label == "00_not_food" or conf_value < CONFIDENCE_THRESHOLD:
        nutrition = NOT_FOOD_RESPONSE
        raw_label = "00_not_food"
        print(f"[Predict] Rejected — label: {class_names[predicted_idx.item()]}, confidence: {conf_value}% (threshold: {CONFIDENCE_THRESHOLD}%)")
    else:
        nutrition = get_nutrition_from_db(raw_label)
        print(f"[Predict] Accepted — label: {raw_label}, confidence: {conf_value}%")

    return {
        "status":     "success",
        "raw_label":  raw_label,
        "food_name":  nutrition["food_name"],
        "confidence": conf_value,
        "nutrition":  nutrition,
    }

@app.get("/")
def read_root():
    return {
        "message": "Malaysian Food Recognition API is running.",
        "usage":   "POST /predict with an image file to identify Malaysian food.",
        "docs":    "/docs"
    }

@app.get("/foods")
def list_all_foods():
    """Returns all foods currently stored in the database."""
    try:
        conn   = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT food_key, food_name, calories, category, region
            FROM foods ORDER BY food_name
        """)
        rows = cursor.fetchall()
        conn.close()
        return {
            "total": len(rows),
            "foods": [
                {
                    "food_key": r[0],
                    "food_name": r[1],
                    "calories": r[2],
                    "category": r[3],
                    "region": r[4]
                }
                for r in rows
            ]
        }
    except Exception as e:
        return {"error": str(e)}
