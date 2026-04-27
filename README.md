# Blueprint Metadata Extractor

Extract and validate blueprint title-block metadata from image files or image URLs using Claude Sonnet 4.6 + Pydantic validation.

## Architecture

- `src/providers.py`: Anthropic API integration (base64 image upload, retries).
- `src/models.py`: Pydantic schema and strict `page_id` validation.
- `src/extractor.py`: Orchestration for source loading + concurrent extraction.
- `main.py`: CLI entrypoint.

## Validation Rule

`page_id` is validated with:

`^[A-Za-z0-9\-\.]+$`

If invalid characters are present, validation raises a `ValueError` via Pydantic.

The prompt instructs the model to strip illegal `page_id` characters before returning JSON, but schema validation remains strict and authoritative. If the model still returns an invalid `page_id`, that item fails validation by design.

For evaluation transparency, report both:
- `strict_pass_rate`: pass rate with strict schema only (no post-processing)
- `normalized_pass_rate`: optional benchmark-only metric after non-destructive normalization

Optional normalization mode for non-strict runs:
- `PAGE_ID_NORMALIZATION_MODE=off` (default): strict behavior, no normalization
- `PAGE_ID_NORMALIZATION_MODE=soft`: remove non `[A-Za-z0-9-.]` characters from `page_id` before schema validation
- Use `soft` only for benchmark/fallback runs; keep `off` for scoring-grade strict validation

## Setup

### 1) Install dependencies

```bash
uv sync
```

### 2) Create env file

```bash
cp .env.sample .env
```

### 3) Choose provider setup

Use one of the following provider-specific configurations in `.env`.

#### Anthropic setup (recommended default)

```env
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your_key_here
ANTHROPIC_MODEL=claude-sonnet-4-6
ANTHROPIC_MAX_TOKENS=500
ANTHROPIC_TEMPERATURE=0.0
```

#### ChatGPT setup

```env
LLM_PROVIDER=chatgpt
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-5.5
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MAX_COMPLETION_TOKENS=2000
OPENAI_REASONING_EFFORT=low
```

#### Local LLaVA setup (OpenAI-compatible endpoint)

```env
LLM_PROVIDER=llava
LLAVA_MODEL=llava
LLAVA_BASE_URL=http://localhost:11434/v1
```

### 4) Optional experiment controls

```env
PROMPT_VARIANT=default
PAGE_ID_NORMALIZATION_MODE=off
```

### 5) Quick smoke run

```bash
uv run python main.py "https://example.com/blueprint.png" --progress --concurrency 8
```

## Usage

```bash
uv run python main.py path/to/page1.png path/to/page2.jpg
uv run python main.py "https://example.com/blueprint.png" --concurrency 8
uv run python main.py path/to/page1.png path/to/page2.jpg --progress
uv run python main.py path/to/page1.png --provider anthropic
uv run python main.py path/to/page1.png --provider chatgpt
uv run python main.py path/to/page1.png --provider llava
uv run python main.py path/to/page1.png --prompt-variant default
uv run python main.py path/to/page1.png --prompt-variant strict_labels

uv run python main.py https://img-dev.materialspace.ai/1/0266b6c7-3662-49/b801c238-0654-48/2feaf5c35f834b70_page_235.png https://img-dev.materialspace.ai/1/0267d631-0917-44/1234b188-8c16-4b/f9346454e3874c35_page_24.png --progress --concurrency 8

```

Provider selection is supported via CLI (`--provider`) or env var (`LLM_PROVIDER`).
Supported providers: `anthropic`, `chatgpt`, `llava`.
Prompt A/B selection is supported via CLI (`--prompt-variant`) or env var (`PROMPT_VARIANT`).
Supported variants: `default`, `strict_labels`.

Provider env vars:
- `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, `ANTHROPIC_MAX_TOKENS`, `ANTHROPIC_TEMPERATURE`
- `PROMPT_VARIANT`
- `PAGE_ID_NORMALIZATION_MODE` (`off` or `soft`)
- `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL`, `OPENAI_MAX_COMPLETION_TOKENS`, `OPENAI_REASONING_EFFORT`
- `LLAVA_MODEL`, `LLAVA_BASE_URL` (no API key required for local OpenAI-compatible endpoints)

### Deterministic provider settings

For stable A/B and scoring runs, keep deterministic settings enabled:

- `anthropic`: `ANTHROPIC_TEMPERATURE=0.0`, fixed `ANTHROPIC_MAX_TOKENS` (default `500`)
- `chatgpt`: fixed `OPENAI_MAX_COMPLETION_TOKENS` (default `2000`) and `OPENAI_REASONING_EFFORT=low`
- `llava`: enforced JSON mode + `temperature=0.0` in provider defaults

Scoring runs should use deterministic settings.

## Streamlit UI

Run the Streamlit app (loads image list + expected values from `tests/test_image_extraction.py`):

```bash
uv run streamlit run streamlit_app.py
```

In the UI:
- Click **Run extraction for all images** to execute the same extraction flow.
- Each section shows the image, expected values (left), and extraction result (right).
- Image is shown large (about 80% viewport width in the main display area), and can be opened fullscreen from the Streamlit image viewer.

Outputs JSON with per-source status:
- `status: "ok"` with `metadata`
- `status: "error"` with an error message

## Retry and Backoff

LLM extraction requests use retry with exponential backoff (`tenacity`) in `src/providers.py`:

- Max attempts: `4`
- Backoff: exponential (`multiplier=1`, `min=1s`, `max=12s`)
- Retries on:
  - `RateLimitError`
  - `APIStatusError`
  - `APIConnectionError`

## Error Handling

The extractor fails gracefully per image source. If one source fails, others continue processing.

Handled cases include:
- Network issues or inaccessible image URLs/files.
- Non-JSON / malformed model output.
- Validation errors for extracted fields.

Per-source output on failure:
- `status: "error"`
- `error: "<human-readable message>"`

## Run Tests

Run validation tests:

```bash
uv run pytest -q tests/test_validation.py
```

Run all image extraction tests:

```bash
uv run pytest -q tests/test_image_extraction.py
```

Run one image test only (replace token with a unique URL fragment from the test case):

```bash
uv run pytest -q tests/test_image_extraction.py -k "2feaf5c35f834b70_page_235"
```

If image tests are skipped, ensure `.env` contains `ANTHROPIC_API_KEY` (and optionally `ANTHROPIC_MODEL`) and rerun pytest from the project root.

For detailed test output (tracebacks, xfail/skip reasons, verbose case names):

```bash
uv run pytest tests/test_image_extraction.py -vv -s --tb=long -rA
```

For one image test with detailed output:

```bash
uv run pytest tests/test_image_extraction.py -k "2feaf5c35f834b70_page_235" -vv -s --tb=long -rA
```

For focused expected-vs-actual failure details without code dump:

```bash
uv run pytest tests/test_image_extraction.py -vv --tb=line -rA --maxfail=1
```

For one image with expected-vs-actual details:

```bash
uv run pytest tests/test_image_extraction.py -k "2feaf5c35f834b70_page_235" -vv --tb=line -rA --maxfail=1
```

For live colored parsed-vs-expected lines printed during assertions:

```bash
uv run pytest tests/test_image_extraction.py -s -vv --color=yes --tb=line -rA
```

For one image with live colored parsed-vs-expected lines:

```bash
uv run pytest tests/test_image_extraction.py -k "f9346454e3874c35_page_24" -s -vv --color=yes --tb=line -rA
```
