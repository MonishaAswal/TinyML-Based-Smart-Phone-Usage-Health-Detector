import pandas as pd

data = {
    "screen_time": [2, 3, 4, 5, 7, 9],
    "unlocks": [20, 30, 40, 60, 80, 100],
    "night_usage": [0, 0.5, 1, 1.5, 2, 3],
    "label": ["Healthy", "Healthy", "Moderate", "Moderate", "Addicted", "Addicted"]
}

df = pd.DataFrame(data)
df.to_csv("phone_usage_data.csv", index=False)

print("Smartphone usage dataset created")
