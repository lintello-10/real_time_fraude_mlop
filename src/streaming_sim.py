import time
import random
import requests

API_URL = "http://127.0.0.1:8000/predict"

CATEGORIES = ["retail", "electronics", "travel", "food", "entertainment", "services"]

def simulate():
    print("🚀 Starting transaction stream...")
    txn_id = 1
    while True:
        # Generate a realistic transaction
        payload = {
            "TransactionID": f"TXN-{txn_id:04d}",
            "Amount": round(random.uniform(10.0, 5000.0), 2),
            "Hour": random.randint(0, 23),
            "CustomerAge": random.randint(18, 70),
            "DistanceToHome": round(random.uniform(0.0, 100.0), 2),
            "IsForeignTransaction": random.choice([0, 1]),
            "Category": random.choice(CATEGORIES)
        }

        try:
            response = requests.post(API_URL, json=payload, timeout=2)
            if response.status_code == 200:
                result = response.json()
                print(f"[{result['status']}] ID: {payload['TransactionID']} | Probability: {result['fraud_probability']:.2%}")
            else:
                print(f"API Error: {response.status_code}")
        except Exception as e:
            print(f"Could not reach the API: {e}")

        txn_id += 1
        time.sleep(2)

if __name__ == "__main__":
    simulate()