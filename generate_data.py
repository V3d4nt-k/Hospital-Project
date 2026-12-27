"""Create the fictional Pune district price dataset."""
import random
from pathlib import Path

import pandas as pd

CSV = Path(__file__).with_name("costs.csv")
# Package in rupees, min/max age, min/max nights. Demo scope only.
RULES = {
    "Appendix surgery":      (48000, 5, 85, 1, 6),
    "Cataract surgery":      (35000, 40, 95, 0, 1),
    "Normal delivery":       (32000, 18, 45, 1, 4),
    "Caesarean delivery":    (58000, 18, 45, 3, 7),
    "Knee replacement":      (185000, 40, 90, 3, 10),
    "Hip replacement":       (195000, 25, 90, 3, 12),
    "Angioplasty":           (135000, 25, 90, 1, 5),
    "Heart bypass":          (255000, 25, 85, 5, 15),
    "Gallbladder removal":   (55000, 18, 85, 1, 5),
    "Hernia repair":         (45000, 5, 85, 1, 5),
    "Kidney stone removal":  (46000, 18, 85, 1, 5),
    "Dengue":                (9500, 5, 90, 2, 10),
    "Typhoid":               (8000, 5, 90, 2, 10),
    "Pneumonia":             (14000, 5, 90, 3, 14),
    "One dialysis session":  (2400, 18, 95, 0, 0),
}
HOSPITALS = ["Hospital " + letter for letter in "ABCDEF"]
RATES = [0.85, 0.94, 1.00, 1.09, 1.18, 1.28]
ROOMS = {"General": 1800, "Semi-private": 3200, "Private": 5200,
         "Day care": 0}
COLUMNS = ["treatment", "hospital", "room_type", "age",
           "days_admitted", "existing_illness", "total_cost"]


def rooms(days):
    return [name for name, rate in ROOMS.items() if bool(rate) == bool(days)]


def generate():
    rng = random.Random(42)
    rows = []
    for i, (name, rule) in enumerate(RULES.items()):
        base, young, old, short, long = rule
        for j in range(1000):
            h = (i * 1000 + j) % 6  # Balance the six hospitals.
            # Rotate age groups for five equal, disjoint evaluation folds.
            age = rng.choice(range(young + j % 5, old + 1, 5))
            days = rng.randint(short, long)
            room = rng.choice(rooms(days))
            illness = rng.choice(["No", "Yes"])
            price = (base + days * ROOMS[room]) * RATES[(h + i) % 6]
            if age >= 60:
                price *= 1.05
            if illness == "Yes":
                price *= 1.10
            cost = round(price * rng.uniform(0.97, 1.03))
            rows.append([name, HOSPITALS[h], room, age, days, illness, cost])
    rng.shuffle(rows)
    return pd.DataFrame(rows, columns=COLUMNS)


if __name__ == "__main__":
    generate().to_csv(CSV, index=False)
    print("Saved 15,000 simulated bills to", CSV)
