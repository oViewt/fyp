"""
create_db.py
─────────────────────────────────────────────────────────────────
Reads nutrition_data.json and builds a SQLite database file
(malaysia_food.db) with a proper relational schema.

Run this script once to create/recreate the database:
    python3 create_db.py

To add more foods later:
    1. Add a new entry to nutrition_data.json
    2. Re-run this script — it will recreate the database cleanly.
─────────────────────────────────────────────────────────────────
"""

import sqlite3
import json
import os

JSON_FILE = "nutrition_data.json"
DB_FILE   = "malaysia_food.db"

# ── Load JSON data ───────────────────────────────────────────────
with open(JSON_FILE, "r", encoding="utf-8") as f:
    foods = json.load(f)

# ── Connect to SQLite (creates the file if it doesn't exist) ─────
conn   = sqlite3.connect(DB_FILE)
cursor = conn.cursor()

# ── Create schema ────────────────────────────────────────────────
# Drop and recreate for a clean rebuild each time
cursor.execute("DROP TABLE IF EXISTS foods")

cursor.execute("""
    CREATE TABLE foods (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        food_key     TEXT    UNIQUE NOT NULL,
        food_name    TEXT    NOT NULL,
        calories     INTEGER NOT NULL,
        carbs        REAL    NOT NULL,
        protein      REAL    NOT NULL,
        fat          REAL    NOT NULL,
        serving_size TEXT,
        description  TEXT,
        region       TEXT,
        category     TEXT,
        created_at   DATETIME DEFAULT CURRENT_TIMESTAMP
    )
""")

# ── Insert all foods from JSON ───────────────────────────────────
inserted = 0
for food in foods:
    cursor.execute("""
        INSERT INTO foods
            (food_key, food_name, calories, carbs, protein, fat,
             serving_size, description, region, category)
        VALUES
            (:food_key, :food_name, :calories, :carbs, :protein, :fat,
             :serving_size, :description, :region, :category)
    """, food)
    inserted += 1
    print(f" Inserted: {food['food_name']}")

conn.commit()

# ── Verify ───────────────────────────────────────────────────────
cursor.execute("SELECT COUNT(*) FROM foods")
total = cursor.fetchone()[0]

cursor.execute("SELECT food_key, food_name, calories FROM foods ORDER BY food_name")
rows = cursor.fetchall()

conn.close()

print(f"\n{'='*50}")
print(f"Database created: {DB_FILE}")
print(f"Total records   : {total}")
print(f"{'='*50}")
print(f"\n{'Food Key':<25} {'Name':<22} {'kcal':>5}")
print(f"{'-'*52}")
for row in rows:
    print(f"{row[0]:<25} {row[1]:<22} {row[2]:>5}")
print(f"\n malaysia_food.db is ready. api.py will now query this database.")
