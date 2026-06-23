"""
Trace generator for the expense-approval agent.

Runs each eval case from the dataset through the local ADK workflow runner,
intercepts HITL approval steps (RequestInput), automates human decisions,
and serializes the full traces into a format that `agents-cli eval grade`
can consume.

Usage:
    uv run python tests/eval/generate_traces.py

Output:
    artifacts/traces/generated_traces.json
"""

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path so `app` is importable
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env before importing the app (mirrors what ADK does at startup)
from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from google.adk.runners import InMemoryRunner
from google.genai import types

from app.agent import app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATASET_PATH = PROJECT_ROOT / "tests" / "eval" / "datasets" / "basic-dataset.json"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "traces"
OUTPUT_FILE = OUTPUT_DIR / "generated_traces.json"

# Cases that should be rejected by the human reviewer (prompt injection)
REJECTION_CASE_IDS = {"prompt_injection_attack"}


# ---------------------------------------------------------------------------
# HITL decision logic
# ---------------------------------------------------------------------------

def decide_approval(case_id: str, events_so_far: list[dict]) -> str:
    """Determine the human response for a HITL pause.

    - Prompt injection cases are always rejected.
    - Everything else is approved.
    """
    if case_id in REJECTION_CASE_IDS:
        return "reject security violation detected in description"
    return "approve"


# ---------------------------------------------------------------------------
# Trace runner
# ---------------------------------------------------------------------------

async def run_single_case(
    runner: InMemoryRunner,
    case: dict,
) -> dict:
    """Run one eval case through the workflow and collect the full trace.

    Returns a dict in the agents-cli eval trace format:
        {
            "eval_case_id": "...",
            "prompt": { ... },
            "agent_data": { "turns": [ { "turn_index": 0, "events": [...] } ] },
        }
    """
    case_id = case["eval_case_id"]
    prompt = case["prompt"]
    prompt_text = prompt["parts"][0]["text"]

    logger.info("=== Running case: %s ===", case_id)

    session = await runner.session_service.create_session(
        app_name="app", user_id=f"eval_{case_id}"
    )

    msg = types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])

    events_collected: list[dict] = []
    # First event is always the user prompt
    events_collected.append({
        "author": "user",
        "content": {"role": "user", "parts": [{"text": prompt_text}]},
    })

    # --- Turn 1: run the workflow until it completes or pauses for HITL ---
    hitl_interrupt_id = None
    async for event in runner.run_async(
        user_id=f"eval_{case_id}", session_id=session.id, new_message=msg
    ):
        # Collect content events
        if hasattr(event, "content") and event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, "text") and part.text:
                    events_collected.append({
                        "author": "agent",
                        "content": {"role": "model", "parts": [{"text": part.text}]},
                    })

        # Detect HITL pause
        if hasattr(event, "actions") and event.actions:
            ri = getattr(event.actions, "request_input", None)
            if ri:
                hitl_interrupt_id = ri.interrupt_id
                events_collected.append({
                    "author": "agent",
                    "content": {
                        "role": "model",
                        "parts": [{"text": f"[HITL_PAUSE:{ri.interrupt_id}] {ri.message}"}],
                    },
                })
                logger.info("  HITL pause detected: %s", ri.interrupt_id)

    # --- Turn 2: if HITL paused, send the human decision and resume ---
    if hitl_interrupt_id:
        human_reply = decide_approval(case_id, events_collected)
        logger.info("  Human decision: %s", human_reply)

        events_collected.append({
            "author": "user",
            "content": {"role": "user", "parts": [{"text": human_reply}]},
        })

        resume_msg = types.Content(
            role="user", parts=[types.Part.from_text(text=human_reply)]
        )
        async for event in runner.run_async(
            user_id=f"eval_{case_id}",
            session_id=session.id,
            new_message=resume_msg,
        ):
            if hasattr(event, "content") and event.content and event.content.parts:
                for part in event.content.parts:
                    if hasattr(part, "text") and part.text:
                        events_collected.append({
                            "author": "agent",
                            "content": {"role": "model", "parts": [{"text": part.text}]},
                        })

    logger.info("  Collected %d events", len(events_collected))

    return {
        "eval_case_id": case_id,
        "prompt": prompt,
        "agent_data": {
            "turns": [
                {
                    "turn_index": 0,
                    "events": events_collected,
                }
            ],
        },
    }


async def main() -> None:
    # Load dataset
    with open(DATASET_PATH) as f:
        dataset = json.load(f)

    cases = dataset["eval_cases"]
    logger.info("Loaded %d eval cases from %s", len(cases), DATASET_PATH)

    # Create runner
    runner = InMemoryRunner(app=app)

    # Run all cases
    results = []
    for case in cases:
        try:
            trace = await run_single_case(runner, case)
            results.append(trace)
        except Exception:
            logger.exception("Failed to run case: %s", case.get("eval_case_id"))
            # Still include the case with an error marker
            results.append({
                "eval_case_id": case.get("eval_case_id", "unknown"),
                "prompt": case.get("prompt", {}),
                "agent_data": {"turns": [{"turn_index": 0, "events": [
                    {"author": "agent", "content": {
                        "role": "model",
                        "parts": [{"text": "[ERROR] Trace generation failed"}],
                    }},
                ]}]},
            })

    # Write output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = {"eval_cases": results}
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info("Wrote %d traces to %s", len(results), OUTPUT_FILE)


if __name__ == "__main__":
    asyncio.run(main())
