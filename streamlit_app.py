from __future__ import annotations

import asyncio
import base64
import html
import io
import os
import re
from typing import Any

import httpx
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from PIL import Image

from src.extractor import BlueprintExtractor
from src.providers import PROMPT_ARCHITECT, PROMPT_PAGE, PROMPT_PROJECT, create_provider
from tests.test_image_extraction import TEST_CASES

DEFAULT_CONCURRENCY = 10
MAX_UI_IMAGE_BYTES = 5 * 1024 * 1024


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _format_prompt_blocks(prompt: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", prompt.strip())
    return "\n".join(part for part in parts if part)


def _split_page_prompt_sections(prompt_page: str) -> tuple[str, str]:
    parts = re.split(r"(?<=[.!?])\s+", prompt_page.strip())
    page_id_parts: list[str] = []
    page_name_parts: list[str] = []
    mode = "page_id"
    for part in parts:
        if part.startswith("For page_name:"):
            mode = "page_name"
        if mode == "page_id":
            page_id_parts.append(part)
        else:
            page_name_parts.append(part)
    return " ".join(page_id_parts).strip(), " ".join(page_name_parts).strip()


def _prompt_section_html(title: str, body: str) -> str:
    cleaned_body = body.strip()
    if cleaned_body.lower().startswith(title.lower()):
        cleaned_body = cleaned_body[len(title) :].lstrip()
    safe_body = html.escape(_format_prompt_blocks(cleaned_body)).replace("\n", "<br/>")
    return (
        '<div style="margin-bottom: 0.9rem;">'
        f'<strong>{html.escape(title)}</strong><br/>'
        f"{safe_body}"
        "</div>"
    )


def _expected_rows(expected: dict[str, str]) -> list[dict[str, str]]:
    return [
        {"field": "page_id", "value": expected["page_id"]},
        {"field": "page_name", "value": expected["page_name"]},
        {"field": "project_name", "value": expected["project_name"]},
        {"field": "architect", "value": expected["architect"]},
    ]


def _result_rows(result: dict[str, Any] | None) -> list[dict[str, str]]:
    if not result:
        return [
            {"field": "page_id", "value": ""},
            {"field": "page_name", "value": ""},
            {"field": "project_name", "value": ""},
            {"field": "architect", "value": ""},
        ]
    if result.get("status") != "ok":
        return [{"field": "error", "value": _normalize_text(result.get("error", "Unknown error"))}]

    metadata = result.get("metadata", {})
    if not isinstance(metadata, dict):
        return [{"field": "error", "value": "Invalid metadata response"}]

    return [
        {"field": "page_id", "value": _normalize_text(metadata.get("page_id"))},
        {"field": "page_name", "value": _normalize_text(metadata.get("page_name"))},
        {"field": "project_name", "value": _normalize_text(metadata.get("project_name"))},
        {"field": "architect", "value": _normalize_text(metadata.get("architect"))},
    ]


def _render_rows_html(rows: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for row in rows:
        field = html.escape(_normalize_text(row.get("field", "")))
        value = html.escape(_normalize_text(row.get("value", "")))
        parts.append(f'<div class="bp-row"><span class="bp-key">{field}:</span>{value}</div>')
    return "".join(parts)


def _render_fixed_width_table(rows: list[dict[str, str]], key: str) -> None:
    header = (
        "<thead><tr>"
        "<th style='width: 34%;'>field</th>"
        "<th style='width: 66%;'>value</th>"
        "</tr></thead>"
    )
    body_rows: list[str] = []
    for row in rows:
        field = html.escape(_normalize_text(row.get("field", "")))
        value = html.escape(_normalize_text(row.get("value", "")))
        body_rows.append(f"<tr><td>{field}</td><td>{value}</td></tr>")
    body = "<tbody>" + "".join(body_rows) + "</tbody>"

    st.markdown(
        (
            "<style>"
            f"#fixed-table-{key} table {{ width: 100%; table-layout: fixed; border-collapse: collapse; }}"
            f"#fixed-table-{key} th, #fixed-table-{key} td {{ border: 1px solid rgba(120,120,120,0.35); padding: 6px 8px; text-align: left; vertical-align: top; word-break: break-word; }}"
            f"#fixed-table-{key} th {{ background: rgba(120,120,120,0.10); font-weight: 700; }}"
            "</style>"
            f"<div id='fixed-table-{key}'><table>{header}{body}</table></div>"
        ),
        unsafe_allow_html=True,
    )


def _rows_table_html(rows: list[dict[str, str]]) -> str:
    row_html: list[str] = []
    for row in rows:
        field = html.escape(_normalize_text(row.get("field", "")))
        value = html.escape(_normalize_text(row.get("value", "")))
        row_html.append(f"<tr><td>{field}</td><td>{value}</td></tr>")
    return (
        "<table class='overlay-table'>"
        "<thead><tr><th style='width:34%'>field</th><th style='width:66%'>value</th></tr></thead>"
        f"<tbody>{''.join(row_html)}</tbody>"
        "</table>"
    )


async def _run_extraction(sources: list[str], concurrency: int) -> list[dict[str, Any]]:
    provider = create_provider(os.getenv("LLM_PROVIDER", "anthropic"))  # type: ignore[arg-type]
    try:
        extractor = BlueprintExtractor(provider=provider, concurrency=concurrency)
        return await extractor.extract_many(sources)
    finally:
        await provider.aclose()


async def _run_extraction_with_progress(
    sources: list[str],
    concurrency: int,
    on_progress: Any,
) -> list[dict[str, Any]]:
    provider = create_provider(os.getenv("LLM_PROVIDER", "anthropic"))  # type: ignore[arg-type]
    try:
        extractor = BlueprintExtractor(provider=provider, concurrency=concurrency)
        return await extractor.extract_many(sources, on_progress=on_progress)
    finally:
        await provider.aclose()


def _to_data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


@st.cache_data(show_spinner=False, ttl=3600, max_entries=256)
def _build_ui_image_data_url(image_url: str) -> str:
    response = httpx.get(image_url, timeout=45)
    response.raise_for_status()
    image_bytes = response.content
    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
    mime = content_type if content_type.startswith("image/") else "image/png"
    if len(image_bytes) <= MAX_UI_IMAGE_BYTES:
        return _to_data_url(image_bytes, mime=mime)

    image = Image.open(io.BytesIO(image_bytes))
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")

    width, height = image.size
    longest = max(width, height)
    if longest > 2400:
        scale = 2400 / longest
        image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.LANCZOS)

    quality_steps = [85, 75, 65, 55, 45]
    scale_steps = [1.0, 0.85, 0.7, 0.55]
    base_image = image
    for scale in scale_steps:
        working = base_image
        if scale < 1.0:
            w, h = base_image.size
            working = base_image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        for quality in quality_steps:
            buffer = io.BytesIO()
            working.save(buffer, format="JPEG", quality=quality, optimize=True)
            candidate = buffer.getvalue()
            if len(candidate) <= MAX_UI_IMAGE_BYTES:
                return _to_data_url(candidate, mime="image/jpeg")

    fallback = io.BytesIO()
    base_image.save(fallback, format="JPEG", quality=40, optimize=True)
    return _to_data_url(fallback.getvalue(), mime="image/jpeg")


def _render_clickable_image(
    image_url: str,
    index: int,
    prompt_html: str,
    expected_rows: list[dict[str, str]],
    result_rows: list[dict[str, str]],
) -> None:
    try:
        ui_image_src = _build_ui_image_data_url(image_url)
    except Exception:
        ui_image_src = image_url
    element_id = f"img-lightbox-{index}"
    expected_html = _rows_table_html(expected_rows)
    result_html = _rows_table_html(result_rows)
    html = f"""
    <style>
      .preview-{element_id} {{
        width: 52vw;
        max-width: 100%;
        cursor: zoom-in;
        border-radius: 8px;
      }}
      .overlay-{element_id} {{
        display: none;
        position: fixed;
        inset: 0;
        background: rgba(0, 0, 0, 0.92);
        z-index: 99999;
        align-items: center;
        justify-content: center;
        padding: 0;
      }}
      .overlay-{element_id}.open {{
        display: flex;
      }}
      .overlay-content-{element_id} {{
        width: 100vw;
        height: 100vh;
        display: grid;
        grid-template-columns: minmax(0, 1fr) 34vw;
      }}
      .stage-{element_id} {{
        width: 100%;
        height: 100%;
        overflow: hidden;
        cursor: grab;
        position: relative;
        background: rgba(0, 0, 0, 0.96);
      }}
      .stage-{element_id}.dragging {{
        cursor: grabbing;
      }}
      .fullscreen-{element_id} {{
        width: auto;
        height: auto;
        max-width: 100vw;
        max-height: 100vh;
        object-fit: contain;
        transform-origin: center center;
        user-select: none;
        -webkit-user-drag: none;
        pointer-events: none;
      }}
      .sidepanel-{element_id} {{
        height: 100%;
        background: #ffffff;
        color: #111111;
        border-left: 1px solid rgba(120, 120, 120, 0.4);
        padding: 56px 12px 12px 12px;
        overflow: auto;
      }}
      .side-toggle-{element_id} {{
        display: flex;
        gap: 8px;
        margin-bottom: 10px;
      }}
      .side-toggle-btn-{element_id} {{
        border: 1px solid rgba(90, 90, 90, 0.35);
        background: #f5f5f5;
        color: #111111;
        font-size: 13px;
        border-radius: 6px;
        padding: 5px 10px;
        cursor: pointer;
      }}
      .side-toggle-btn-{element_id}.active {{
        background: #0a66c2;
        color: white;
      }}
      .overlay-section-title-{element_id} {{
        font-weight: 700;
        margin: 2px 0 6px 0;
      }}
      .overlay-table {{
        width: 100%;
        table-layout: fixed;
        border-collapse: collapse;
        margin-bottom: 10px;
      }}
      .overlay-table th, .overlay-table td {{
        border: 1px solid rgba(120, 120, 120, 0.35);
        padding: 6px 8px;
        text-align: left;
        vertical-align: top;
        word-break: break-word;
      }}
      .overlay-table th {{
        background: rgba(120, 120, 120, 0.10);
        font-weight: 700;
      }}
      .overlay-prompt-{element_id} {{
        border: 1px solid rgba(120, 120, 120, 0.35);
        border-radius: 8px;
        padding: 8px;
        background: #ffffff;
        line-height: 1.35;
        font-size: 0.95rem;
      }}
      .hidden-{element_id} {{
        display: none;
      }}
      .toolbar-{element_id} {{
        position: fixed;
        top: 12px;
        left: 16px;
        display: flex;
        gap: 8px;
        z-index: 100000;
      }}
      .toolbtn-{element_id} {{
        border: 1px solid rgba(255, 255, 255, 0.35);
        background: rgba(0, 0, 0, 0.45);
        color: white;
        font-size: 14px;
        border-radius: 6px;
        padding: 6px 10px;
        cursor: pointer;
      }}
      .close-{element_id} {{
        position: fixed;
        top: 12px;
        right: 16px;
        font-size: 36px;
        line-height: 1;
        color: white;
        background: rgba(0, 0, 0, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.35);
        border-radius: 8px;
        padding: 2px 10px 6px 10px;
        cursor: pointer;
        z-index: 100001;
      }}
    </style>
    <img src="{ui_image_src}" class="preview-{element_id}" id="thumb-{element_id}" draggable="false" />
    <div class="overlay-{element_id}" id="overlay-{element_id}">
      <div class="toolbar-{element_id}">
        <button class="toolbtn-{element_id}" id="zoom-in-{element_id}" aria-label="Zoom in">+</button>
        <button class="toolbtn-{element_id}" id="zoom-out-{element_id}" aria-label="Zoom out">-</button>
        <button class="toolbtn-{element_id}" id="reset-{element_id}" aria-label="Reset">Reset</button>
      </div>
      <button class="close-{element_id}" id="close-{element_id}" aria-label="Close">x</button>
      <div class="overlay-content-{element_id}">
        <div class="stage-{element_id}" id="stage-{element_id}">
          <img src="{ui_image_src}" class="fullscreen-{element_id}" id="full-{element_id}" draggable="false" />
        </div>
        <div class="sidepanel-{element_id}">
          <div class="side-toggle-{element_id}">
            <button class="side-toggle-btn-{element_id} active" id="show-er-{element_id}" aria-label="Show expected and result">Expected / Result</button>
            <button class="side-toggle-btn-{element_id}" id="show-prompt-{element_id}" aria-label="Show prompt">Prompt</button>
          </div>
          <div id="panel-er-{element_id}">
            <div class="overlay-section-title-{element_id}">Expected</div>
            {expected_html}
            <div class="overlay-section-title-{element_id}">Result</div>
            {result_html}
          </div>
          <div id="panel-prompt-{element_id}" class="hidden-{element_id}">
            <div class="overlay-section-title-{element_id}">System Instructions</div>
            <div class="overlay-prompt-{element_id}">{prompt_html}</div>
          </div>
        </div>
      </div>
    </div>
    <script>
      const thumb = document.getElementById("thumb-{element_id}");
      const overlay = document.getElementById("overlay-{element_id}");
      const closeBtn = document.getElementById("close-{element_id}");
      const zoomInBtn = document.getElementById("zoom-in-{element_id}");
      const zoomOutBtn = document.getElementById("zoom-out-{element_id}");
      const resetBtn = document.getElementById("reset-{element_id}");
      const showERBtn = document.getElementById("show-er-{element_id}");
      const showPromptBtn = document.getElementById("show-prompt-{element_id}");
      const panelER = document.getElementById("panel-er-{element_id}");
      const panelPrompt = document.getElementById("panel-prompt-{element_id}");
      const stage = document.getElementById("stage-{element_id}");
      const full = document.getElementById("full-{element_id}");
      let scale = 1;
      let x = 0;
      let y = 0;
      let dragging = false;
      let startX = 0;
      let startY = 0;
      let rafPending = false;
      let fitWidth = 0;
      let fitHeight = 0;
      let stageWidth = 0;
      let stageHeight = 0;

      function recalcGeometry() {{
        stageWidth = stage.clientWidth || window.innerWidth;
        stageHeight = stage.clientHeight || window.innerHeight;
        const naturalWidth = full.naturalWidth || 0;
        const naturalHeight = full.naturalHeight || 0;
        if (!naturalWidth || !naturalHeight) {{
          fitWidth = stageWidth;
          fitHeight = stageHeight;
          return;
        }}
        const imageRatio = naturalWidth / naturalHeight;
        const stageRatio = stageWidth / stageHeight;
        if (imageRatio >= stageRatio) {{
          fitWidth = stageWidth;
          fitHeight = stageWidth / imageRatio;
        }} else {{
          fitHeight = stageHeight;
          fitWidth = stageHeight * imageRatio;
        }}
      }}

      function clampPan() {{
        const scaledW = fitWidth * scale;
        const scaledH = fitHeight * scale;
        // When zoomed in, allow very wide panning so edges/corners stay reachable.
        const overscroll = scale > 1 ? Math.max(stageWidth, stageHeight) : 120;
        const maxX = Math.max(0, (scaledW - stageWidth) / 2) + overscroll;
        const maxY = Math.max(0, (scaledH - stageHeight) / 2) + overscroll;
        x = Math.max(-maxX, Math.min(maxX, x));
        y = Math.max(-maxY, Math.min(maxY, y));
      }}

      function applyTransform() {{
        clampPan();
        full.style.transform = `translate(${{x}}px, ${{y}}px) scale(${{scale}})`;
        rafPending = false;
      }}

      function requestTransform() {{
        if (rafPending) return;
        rafPending = true;
        requestAnimationFrame(applyTransform);
      }}

      function openOverlay() {{
        overlay.classList.add("open");
        recalcGeometry();
        scale = 1;
        x = 0;
        y = 0;
        requestTransform();
        const overlayContent = document.querySelector(".overlay-content-{element_id}");
        if (overlayContent && overlayContent.requestFullscreen) {{
          overlayContent.requestFullscreen().catch(() => {{}});
        }}
      }}

      function closeOverlay() {{
        overlay.classList.remove("open");
        dragging = false;
        stage.classList.remove("dragging");
        if (document.fullscreenElement && document.exitFullscreen) {{
          document.exitFullscreen().catch(() => {{}});
        }}
      }}

      function clampScale(value) {{
        return Math.max(0.5, Math.min(10, value));
      }}

      function zoomBy(delta) {{
        scale = clampScale(scale + delta);
        requestTransform();
      }}

      thumb.addEventListener("click", openOverlay);
      closeBtn.addEventListener("click", closeOverlay);
      zoomInBtn.addEventListener("click", () => zoomBy(0.25));
      zoomOutBtn.addEventListener("click", () => zoomBy(-0.25));
      resetBtn.addEventListener("click", () => {{
        scale = 1;
        x = 0;
        y = 0;
        requestTransform();
      }});
      showERBtn.addEventListener("click", () => {{
        panelER.classList.remove("hidden-{element_id}");
        panelPrompt.classList.add("hidden-{element_id}");
        showERBtn.classList.add("active");
        showPromptBtn.classList.remove("active");
      }});
      showPromptBtn.addEventListener("click", () => {{
        panelPrompt.classList.remove("hidden-{element_id}");
        panelER.classList.add("hidden-{element_id}");
        showPromptBtn.classList.add("active");
        showERBtn.classList.remove("active");
      }});
      overlay.addEventListener("click", (e) => {{
        if (e.target === overlay) closeOverlay();
      }});
      window.addEventListener("keydown", (e) => {{
        if (e.key === "Escape" || e.key.toLowerCase() === "q") closeOverlay();
      }});

      stage.addEventListener("wheel", (e) => {{
        e.preventDefault();
        const step = e.deltaY < 0 ? 0.2 : -0.2;
        zoomBy(step);
      }}, {{ passive: false }});

      stage.addEventListener("mousedown", (e) => {{
        e.preventDefault();
        dragging = true;
        stage.classList.add("dragging");
        startX = e.clientX - x;
        startY = e.clientY - y;
      }});

      stage.addEventListener("dblclick", () => {{
        closeOverlay();
      }});

      window.addEventListener("mousemove", (e) => {{
        if (!dragging) return;
        x = e.clientX - startX;
        y = e.clientY - startY;
        requestTransform();
      }});

      window.addEventListener("mouseup", () => {{
        dragging = false;
        stage.classList.remove("dragging");
      }});
      document.addEventListener("fullscreenchange", () => {{
        if (!document.fullscreenElement) {{
          overlay.classList.remove("open");
          dragging = false;
          stage.classList.remove("dragging");
        }}
      }});

      full.addEventListener("load", () => {{
        recalcGeometry();
        requestTransform();
      }});
      window.addEventListener("resize", () => {{
        if (!overlay.classList.contains("open")) return;
        recalcGeometry();
        requestTransform();
      }});
      thumb.addEventListener("dragstart", (e) => e.preventDefault());
      full.addEventListener("dragstart", (e) => e.preventDefault());
    </script>
    """
    components.html(html, height=980)


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="Blueprint Metadata UI", layout="wide")
    st.title("Blueprint Metadata Extractor")
    st.caption("Left side: expected example values. Right side: extracted result.")

    st.markdown(
        """
        <style>
        .image-wrap img {
            width: 80vw !important;
            max-width: 100%;
        }
        .image-section {
            border: 1px solid rgba(120, 120, 120, 0.35);
            border-radius: 12px;
            padding: 1rem 1rem 0.5rem 1rem;
            margin: 1rem 0 1.25rem 0;
            background: rgba(255, 255, 255, 0.02);
        }
        .image-section-title {
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .image-section-subtitle {
            font-size: 0.86rem;
            color: rgba(180, 180, 180, 0.95);
            margin-bottom: 0.8rem;
        }
        .run-bar-top {
            position: sticky;
            top: 0.25rem;
            z-index: 999;
            background: rgba(14, 17, 23, 0.92);
            border: 1px solid rgba(250, 250, 250, 0.15);
            border-radius: 10px;
            padding: 0.6rem 0.75rem;
            margin-bottom: 0.75rem;
            backdrop-filter: blur(4px);
        }
        .prompt-panel {
            background: #ffffff;
            color: #111111;
            border-radius: 10px;
            border: 1px solid rgba(120, 120, 120, 0.35);
            padding: 0.75rem;
            white-space: pre-wrap;
            line-height: 1.35;
            font-size: 1.02rem;
            height: 980px;
            overflow-y: auto;
        }
        .bp-sticky-panel {
            position: sticky;
            bottom: 0.4rem;
            z-index: 1000;
            margin-top: 0.8rem;
            background: rgba(255, 255, 255, 0.98);
            border: 1px solid rgba(110, 110, 110, 0.35);
            border-radius: 10px;
            box-shadow: 0 -6px 20px rgba(0, 0, 0, 0.16);
            color: #111111;
            padding: 0.55rem 0.65rem 0.65rem 0.65rem;
        }
        .bp-sticky-title {
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .bp-sticky-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
        }
        .bp-sticky-box {
            border: 1px solid rgba(110, 110, 110, 0.35);
            border-radius: 8px;
            background: #ffffff;
            min-height: 145px;
            max-height: 145px;
            overflow-y: auto;
            padding: 0.4rem 0.5rem;
        }
        .bp-box-title {
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .bp-row {
            font-size: 0.88rem;
            line-height: 1.25;
            margin-bottom: 0.2rem;
            word-break: break-word;
        }
        .bp-key {
            color: #0a66c2;
            margin-right: 0.4rem;
            font-weight: 600;
        }
        .compare-sticky {
            position: sticky;
            top: 4.2rem;
            z-index: 998;
            background: rgba(255, 255, 255, 0.98);
            border: 1px solid rgba(110, 110, 110, 0.35);
            border-radius: 10px;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.14);
            padding: 0.6rem 0.75rem;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    case_list = [(url, expected) for url, expected in TEST_CASES]
    sources = [url for url, _ in case_list]

    if "results_by_source" not in st.session_state:
        st.session_state["results_by_source"] = {}
    if "is_running" not in st.session_state:
        st.session_state["is_running"] = False
    if "run_requested" not in st.session_state:
        st.session_state["run_requested"] = False
    results_by_source: dict[str, dict[str, Any]] = st.session_state["results_by_source"]

    def _request_run() -> None:
        st.session_state["run_requested"] = True
        st.session_state["is_running"] = True

    st.markdown('<div class="run-bar-top">', unsafe_allow_html=True)
    run_clicked = st.button(
        "Run extraction for all images",
        key="run_all_top",
        type="primary",
        use_container_width=True,
        disabled=bool(st.session_state["is_running"]),
        on_click=_request_run,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if run_clicked or st.session_state["is_running"]:
        status_text = "Parsing is running..." if st.session_state["is_running"] else "Ready"
        st.caption(status_text)

    for index, (image_url, expected) in enumerate(case_list, start=1):
        url_tail = image_url.rsplit("/", 1)[-1]
        st.markdown('<div class="image-section">', unsafe_allow_html=True)
        st.markdown(
            f'<div class="image-section-title">Image {index} - Blueprint Review</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="image-section-subtitle">{url_tail}</div>',
            unsafe_allow_html=True,
        )
        prompt_page_id, prompt_page_name = _split_page_prompt_sections(PROMPT_PAGE)
        prompt_html = "".join(
            [
                _prompt_section_html("For architect:", PROMPT_ARCHITECT),
                _prompt_section_html("For project_name:", PROMPT_PROJECT),
                _prompt_section_html("For page_name:", prompt_page_name),
                _prompt_section_html("For page_id:", prompt_page_id),
            ]
        )
        _render_clickable_image(
            image_url=image_url,
            index=index,
            prompt_html=prompt_html,
            expected_rows=_expected_rows(expected),
            result_rows=_result_rows(results_by_source.get(image_url)),
        )
        st.caption("Click image to open fullscreen popup (image + right panel). Press Esc or click outside to close.")
        st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state["run_requested"]:
        progress_placeholder = st.empty()
        status_placeholder = st.empty()
        progress_bar = progress_placeholder.progress(0.0, text="Starting parsing...")

        def on_progress(completed: int, total: int, result: dict[str, Any]) -> None:
            fraction = completed / total if total else 1.0
            source = str(result.get("source", "unknown"))
            status = str(result.get("status", ""))
            progress_bar.progress(
                fraction,
                text=f"Parsing {completed}/{total} - {status.upper()} - {source.rsplit('/', 1)[-1]}",
            )
            status_placeholder.caption(f"Latest: {status.upper()} - {source}")

        try:
            if not os.getenv("ANTHROPIC_API_KEY"):
                st.error("ANTHROPIC_API_KEY is missing. Set it in .env before running.")
            else:
                with st.spinner("Running extraction..."):
                    results = asyncio.run(
                        _run_extraction_with_progress(
                            sources,
                            DEFAULT_CONCURRENCY,
                            on_progress=on_progress,
                        )
                    )
                st.session_state["results_by_source"] = {item["source"]: item for item in results}
                progress_bar.progress(1.0, text="Parsing complete.")
                st.success("Extraction completed.")
        finally:
            st.session_state["run_requested"] = False
            st.session_state["is_running"] = False
            st.rerun()


if __name__ == "__main__":
    main()
