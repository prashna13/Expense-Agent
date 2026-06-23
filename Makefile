.PHONY: install serve playground run lint test generate-traces grade eval clean

# ── Setup ──────────────────────────────────────────────────────────────────
install:                          ## Install all project dependencies
	agents-cli install

# ── Ambient Service ───────────────────────────────────────────────────────
serve:                            ## Run the ambient Pub/Sub service on port 8080
	uv run uvicorn app.fast_api_app:app --host 0.0.0.0 --port 8080 --reload

# ── Development ────────────────────────────────────────────────────────────
playground:                       ## Launch the ADK web playground (port 8080)
	uv run adk web "$(CURDIR)" --port 8080 --reload_agents --trigger_sources pubsub

run:                              ## Quick smoke test — usage: make run PROMPT='{"amount":42,...}'
	agents-cli run "$(PROMPT)"

# ── Quality ────────────────────────────────────────────────────────────────
lint:                             ## Check code quality (ruff)
	agents-cli lint

lint-fix:                         ## Auto-fix lint issues
	agents-cli lint --fix

test:                             ## Run unit and integration tests
	uv run pytest tests/

# ── Evaluation ─────────────────────────────────────────────────────────────
generate-traces:                  ## Generate traces from eval dataset
	uv run python tests/eval/generate_traces.py

grade:                            ## Grade generated traces with LLM-as-judge metrics
	uv run python tests/eval/grade_traces.py

eval: generate-traces grade       ## Run full evaluation (generate + grade)

# ── Cleanup ────────────────────────────────────────────────────────────────
clean:                            ## Remove caches and build artifacts
	uv run python -c "import shutil, pathlib; [shutil.rmtree(p, True) for p in pathlib.Path('.').rglob('__pycache__')]"
