"""
Dataset collector using ddgs (new package name for duckduckgo_search).
Collects images one food class at a time with long delays to avoid rate limiting.
Run this script once per class if needed, or let it run slowly through all classes.
"""
import os
import time
import random
import requests
from ddgs import DDGS

dataset_dir = "../my_malaysia_food"

# One query per class — simpler, less aggressive
foods_to_collect = {
    "Nasi Lemak Malaysia food": "nasi_lemak",
    "Roti Canai Malaysia": "roti_canai",
    "Char Kway Teow Malaysia": "char_kway_teow",
    "Laksa Malaysia noodle": "laksa",
    "Satay Malaysia": "satay",
    "Beef Rendang Malaysia": "beef_rendang",
    "Mee Goreng Mamak Malaysia": "mee_goreng_mamak",
    "Nasi Kerabu Malaysia": "nasi_kerabu",
    "Apam Balik Malaysia": "apam_balik",
    "Cendol Malaysia dessert": "cendol",
    "empty plate food background": "00_not_food",
    "random objects non food": "00_not_food",
}

IMAGES_PER_QUERY = 50  # keep small to avoid rate limits
os.makedirs(dataset_dir, exist_ok=True)

print("[INFO] Starting image collection with slow mode (anti-rate-limit)...")
print("[INFO] This will take ~20-30 minutes. Leave it running.\n")

ddgs = DDGS()

for search_query, folder_name in foods_to_collect.items():
    folder_path = os.path.join(dataset_dir, folder_name)
    os.makedirs(folder_path, exist_ok=True)

    existing = [f for f in os.listdir(folder_path) if f.endswith('.jpg')]
    start_count = len(existing)

    print(f"{'='*45}")
    print(f"Class : {folder_name}")
    print(f"Query : {search_query}")
    print(f"Have  : {start_count} images already")

    # Long initial pause between classes to reset rate limit
    pause = random.uniform(8, 14)
    print(f"Waiting {pause:.1f}s before querying...")
    time.sleep(pause)

    try:
        results = list(ddgs.images(
            search_query,
            safesearch="moderate",
            max_results=IMAGES_PER_QUERY
        ))
        print(f"Found {len(results)} results from search")
    except Exception as e:
        print(f"❌ Search failed: {e}")
        print("Waiting 30s then continuing to next class...")
        time.sleep(30)
        continue

    count = 0
    for r in results:
        image_url = r.get("image")
        if not image_url:
            continue

        try:
            headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
            img_data = requests.get(image_url, timeout=8, headers=headers).content

            # Skip tiny files (likely broken images)
            if len(img_data) < 5000:
                continue

            file_index = start_count + count
            file_path = os.path.join(folder_path, f"{folder_name}_{file_index:03d}.jpg")

            with open(file_path, 'wb') as f:
                f.write(img_data)

            count += 1
            print(f"  ✅ {count}/{IMAGES_PER_QUERY} downloaded")

            # Random delay between image downloads
            time.sleep(random.uniform(1.5, 3.0))

        except Exception:
            continue

    print(f"  Added {count} images. Total: {start_count + count}\n")

print("\n[SUCCESS] Collection done! Run clean_dataset.py next.")