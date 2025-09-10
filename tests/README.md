Test Running (UV)

- All tests

```
PYTHONPATH=. uv run python -m pytest
```

- Single test file

```
PYTHONPATH=. uv run python -m pytest tests/test_web_search.py
```

- Single test function

```
PYTHONPATH=. uv run python -m pytest tests/test_agents_base.py::test_plan_queries_parses_json_and_fences
```

- Useful flags
  - `-q` quiet output
  - `-vv` verbose output
  - `-k <expr>` select tests by substring (e.g., `-k decide`)

| Test                             | Description                                                                                                          |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| test_smoke.py                    | Smoke test of the agent run loop with mocked LLM/search/fetch; asserts output includes a Sources section.            |
| test_web_extract.py              | Verifies HTML cleanup removes script/style/noscript and collapses whitespace.                                        |
| test_web_fetch.py                | Checks content-type detection and fetch_page truncation/non-HTML handling with httpx/time monkeypatched.             |
| test_web_search.py               | Ensures DDG redirect resolution and result parsing/limit using mocked httpx client.                                  |
| test_agents_base.py              | Covers query planning (JSON/fences/bullets), URL normalization, and final answer rendering.                          |
| test_summarize.py                | Tests JSON extraction, safe decision defaults, decide() parse success/error, payload truncation, and note stripping. |
| test_agents_specialized_utils.py | Validates Databricks/AWS category mapping and service normalization helpers with dummy LLMs.                         |
