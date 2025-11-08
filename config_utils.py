# config_utils.py
import json

CONFIG_FILE = "config.json"

def get_alpha(default: float = 0.7) -> float:
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return float(data.get("alpha", default))
    except Exception:
        return default

def set_alpha(value: float):
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump({"alpha": value}, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print("⚠️ Unable to save alpha:", e)
