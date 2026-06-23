# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Ambient FastAPI service for the expense-approval agent.

This replaces the chat-oriented ADK playground with an event-driven web
service that accepts Pub/Sub trigger messages.  Each incoming message is
decoded, fed into the expense_approval_workflow graph, and processed to
completion (auto-approve or pause for human review).

Key design decisions
--------------------
* **Pub/Sub trigger endpoint** — ``trigger_sources=["pubsub"]`` registers
  ``POST /apps/app/trigger/pubsub`` automatically via ADK's built-in
  ``TriggerRouter``.  No custom route needed.

* **Subscription normalization** — Cloud Pub/Sub sends a fully-qualified
  subscription path like
  ``projects/my-project/subscriptions/expense-sub``.
  The built-in trigger converts this to a ``user_id`` by replacing ``/``
  with ``--``, which is ugly in session records.  We monkey-patch the
  Pub/Sub handler to normalize it down to the last path segment (e.g.
  ``expense-sub``).

* **Telemetry** — ``otel_to_cloud=False`` keeps traces local.
  Standard Python ``logging`` is used for console output instead of
  Google Cloud Logging (no ``google.cloud.logging`` import).

* **No web UI** — ``web=False`` disables the dev-ui playground.
  This is a headless ambient service.

Endpoints
---------
- ``POST /apps/app/trigger/pubsub``  ← Pub/Sub push messages go here
- ``POST /feedback``                 ← Human feedback logging
- ``GET  /list-apps``                ← Health-check / discovery
"""

import logging
import os
import re

from fastapi import FastAPI
from google.adk.cli.fast_api import get_fast_api_app

from app.app_utils.typing import Feedback

# ---------------------------------------------------------------------------
# Logging — standard Python logging, no Cloud Logging dependency
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)

# ---------------------------------------------------------------------------
# FastAPI application
#
# trigger_sources=["pubsub"] registers:
#   POST /apps/{app_name}/trigger/pubsub
#
# The ADK TriggerRouter handles:
#   • Base64 decoding of message.data
#   • Session creation (one per trigger)
#   • Concurrency limiting / retry with backoff on 429
# ---------------------------------------------------------------------------

app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=False,                        # headless — no playground UI
    session_service_uri=None,         # in-memory sessions for local dev
    artifact_service_uri=None,        # no GCS artifacts locally
    allow_origins=allow_origins,
    otel_to_cloud=False,              # telemetry stays local
    trigger_sources=["pubsub"],       # ← enables /trigger/pubsub endpoint
)

app.title = "ambient-expense-agent"
app.description = (
    "Ambient expense-approval service. Accepts Pub/Sub trigger messages "
    "and feeds each one into the expense_approval_workflow graph."
)


# ---------------------------------------------------------------------------
# Pub/Sub subscription path normalization
#
# Cloud Pub/Sub push subscriptions send a fully-qualified subscription path:
#     projects/my-project/subscriptions/expense-ingest-sub
#
# The built-in ADK trigger handler converts this to user_id by replacing
# "/" with "--":
#     projects--my-project--subscriptions--expense-ingest-sub
#
# That's ugly in session records.  We wrap the handler to normalize the
# subscription down to its short name *before* ADK processes it:
#     expense-ingest-sub
# ---------------------------------------------------------------------------

_SUBSCRIPTION_RE = re.compile(
    r"^projects/[^/]+/subscriptions/(?P<short>.+)$"
)


def _normalize_subscription(full_path: str) -> str:
    """Extract the short subscription name from a fully-qualified path.

    ``projects/my-project/subscriptions/expense-sub`` → ``expense-sub``

    Falls back to the original value if the pattern doesn't match (e.g.
    local testing where you just pass ``"local-test"``).
    """
    m = _SUBSCRIPTION_RE.match(full_path)
    return m.group("short") if m else full_path


def _patch_trigger_subscription_normalization() -> None:
    """Monkey-patch the registered Pub/Sub trigger route to normalize
    subscription paths before the built-in handler uses them as user_id.

    This runs once at import time.  The patch is surgical — it only wraps
    the route callback, not the router itself.
    """
    for route in app.routes:
        if hasattr(route, "path") and route.path.endswith("/trigger/pubsub"):
            original_endpoint = route.endpoint

            async def _wrapped_endpoint(*args, **kwargs):
                req = kwargs.get("req") or (args[1] if len(args) > 1 else None)
                if req and hasattr(req, "subscription") and req.subscription:
                    req.subscription = _normalize_subscription(req.subscription)
                    logger.info(
                        "Normalized subscription to: %s", req.subscription
                    )
                return await original_endpoint(*args, **kwargs)

            route.endpoint = _wrapped_endpoint
            logger.info("Patched /trigger/pubsub with subscription normalization")
            break


_patch_trigger_subscription_normalization()


# ---------------------------------------------------------------------------
# Feedback endpoint (retained from scaffold)
# ---------------------------------------------------------------------------


@app.post("/feedback")
def collect_feedback(feedback: Feedback) -> dict[str, str]:
    """Collect and log feedback.

    Args:
        feedback: The feedback data to log

    Returns:
        Success message
    """
    logger.info("Feedback received: %s", feedback.model_dump())
    return {"status": "success"}


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
