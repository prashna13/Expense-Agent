"""Send a test Pub/Sub trigger to the ambient expense service."""
import base64
import json
import sys

import requests

expense = {
    "amount": 150.0,
    "submitter": "alice@company.com",
    "category": "software",
    "description": "IDE License",
    "date": "2026-06-06",
}

pubsub_body = {
    "message": {
        "data": base64.b64encode(json.dumps(expense).encode()).decode(),
        "messageId": "msg-001",
        "publishTime": "2026-06-23T15:57:00Z",
    },
    "subscription": "projects/my-corp-project/subscriptions/expense-ingest-sub",
}

print("Sending Pub/Sub trigger...")
sub = pubsub_body["subscription"]
print(f"  Endpoint    : POST /apps/app/trigger/pubsub")
print(f"  Subscription: {sub}")
print(f"  Expense     : amount={expense['amount']}, submitter={expense['submitter']}")
print()

try:
    resp = requests.post(
        "http://127.0.0.1:8080/apps/app/trigger/pubsub",
        json=pubsub_body,
        timeout=60,
    )
    print(f"Status  : {resp.status_code}")
    print(f"Response: {resp.text}")
except Exception as e:
    print(f"Error: {e}", file=sys.stderr)
    sys.exit(1)
