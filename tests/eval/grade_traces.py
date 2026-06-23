"""
Custom LLM-as-judge grader for the expense-approval agent.

Reads traces from generate_traces.py and the metric definitions from
eval_config.yaml, then calls Gemini (via API key) to score each case
on each metric.

This replaces `agents-cli eval grade` which requires Vertex AI / GCP project.
We use the same GOOGLE_API_KEY already configured in .env.

Usage:
    uv run python tests/eval/grade_traces.py

Output:
    artifacts/eval_results/grade_results.json   (machine-readable)
    stdout: summary table + per-case explanations
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import yaml

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from google import genai

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TRACES_PATH = PROJECT_ROOT / "artifacts" / "traces" / "generated_traces.json"
CONFIG_PATH = PROJECT_ROOT / "tests" / "eval" / "eval_config.yaml"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "eval_results"
OUTPUT_FILE = OUTPUT_DIR / "grade_results.json"

JUDGE_MODEL = "gemini-3.1-flash-lite"
INTER_CALL_DELAY = 6  # seconds between judge calls to respect free-tier rate limits


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_traces() -> list[dict]:
    with open(TRACES_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return data["eval_cases"]


def extract_response(case: dict) -> str:
    """Extract the final agent response text from a trace."""
    events = case.get("agent_data", {}).get("turns", [{}])[0].get("events", [])
    agent_events = [e for e in events if e.get("author") == "agent"]
    if agent_events:
        parts = agent_events[-1].get("content", {}).get("parts", [])
        if parts:
            return parts[0].get("text", "")
    return ""


def format_prompt(case: dict) -> str:
    """Extract the user prompt text."""
    parts = case.get("prompt", {}).get("parts", [])
    if parts:
        return parts[0].get("text", "")
    return ""


def format_agent_data(case: dict) -> str:
    """Serialize agent_data for the judge prompt."""
    return json.dumps(case.get("agent_data", {}), indent=2, ensure_ascii=False)


def call_judge(
    client: genai.Client,
    prompt_template: str,
    case: dict,
) -> dict:
    """Call the judge model with a filled prompt template.

    Returns {"score": int, "explanation": str}.
    """
    filled = prompt_template.format(
        prompt=format_prompt(case),
        response=extract_response(case),
        agent_data=format_agent_data(case),
    )

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=JUDGE_MODEL,
                contents=filled,
                config=genai.types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            text = response.text.strip()
            result = json.loads(text)
            return {
                "score": int(result.get("score", 0)),
                "explanation": str(result.get("explanation", "")),
            }
        except Exception as e:
            logger.warning(
                "Judge call attempt %d failed: %s", attempt + 1, str(e)[:120]
            )
            if attempt < 2:
                wait = 6 * (attempt + 1)  # 6s, 12s
                logger.info("    Retrying in %ds...", wait)
                time.sleep(wait)

    return {"score": 0, "explanation": "Judge call failed after 3 attempts"}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    config = load_config()
    traces = load_traces()
    metrics_to_run = config.get("metrics_to_run", [])
    custom_metrics = {m["name"]: m for m in config.get("custom_metrics", [])}

    logger.info(
        "Grading %d cases with %d metrics: %s",
        len(traces), len(metrics_to_run), metrics_to_run,
    )

    client = genai.Client()

    results = []
    for case in traces:
        case_id = case["eval_case_id"]
        case_result = {"eval_case_id": case_id, "metrics": {}}

        for metric_name in metrics_to_run:
            metric_def = custom_metrics.get(metric_name)
            if not metric_def or "prompt_template" not in metric_def:
                logger.warning("Skipping unknown metric: %s", metric_name)
                continue

            logger.info("  Grading %s / %s ...", case_id, metric_name)
            result = call_judge(
                client, metric_def["prompt_template"], case
            )
            case_result["metrics"][metric_name] = result
            time.sleep(INTER_CALL_DELAY)  # respect free-tier rate limits
            logger.info(
                "    score=%d  %s", result["score"], result["explanation"][:80]
            )

        results.append(case_result)

    # Write output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = {"eval_cases": results, "judge_model": JUDGE_MODEL}
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info("Wrote grade results to %s", OUTPUT_FILE)

    # Print summary table
    print()
    print("=" * 90)
    print(f"{'CASE':35s} ", end="")
    for m in metrics_to_run:
        print(f"  {m:>22s}", end="")
    print()
    print("-" * 90)

    for r in results:
        print(f"{r['eval_case_id']:35s} ", end="")
        for m in metrics_to_run:
            score = r["metrics"].get(m, {}).get("score", "?")
            print(f"  {score:>22}", end="")
        print()

    # Per-case explanations
    print()
    print("=" * 90)
    print("PER-CASE EXPLANATIONS")
    print("=" * 90)
    for r in results:
        print(f"\n--- {r['eval_case_id']} ---")
        for m in metrics_to_run:
            info = r["metrics"].get(m, {})
            print(f"  [{m}] score={info.get('score', '?')}")
            print(f"    {info.get('explanation', 'N/A')}")

    # Overall averages
    print()
    print("=" * 90)
    print("AVERAGES")
    print("-" * 90)
    for m in metrics_to_run:
        scores = [
            r["metrics"][m]["score"]
            for r in results
            if m in r["metrics"] and r["metrics"][m]["score"] > 0
        ]
        avg = sum(scores) / len(scores) if scores else 0
        print(f"  {m:35s}  {avg:.1f} / 5.0  (n={len(scores)})")
    print("=" * 90)


if __name__ == "__main__":
    main()
