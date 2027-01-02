#!/usr/bin/env python3
"""Build the static site and publish every repository .math file as a preview."""

from __future__ import annotations

import argparse
import hashlib
import re
import tempfile
import html
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOTS = (
    Path("test/math"),
    Path("test/fixtures"),
    Path("crates/math-engines/tests/fixtures"),
)
TEMPLATE = "{{EXAMPLE_SECTIONS}}"


def group_for(path: Path) -> tuple[str, str]:
    parts = path.parts
    if parts[:3] == ("test", "math", "errors"):
        return "Expected error cases", "Inputs intentionally rejected by parser or model validation tests."
    if parts[:2] == ("test", "math"):
        return "Model examples", "Model and formulation examples from the component's test corpus."
    if parts[:2] == ("test", "fixtures"):
        category = parts[2] if len(parts) > 2 else "general"
        return f"Test fixtures · {category.replace('-', ' ').title()}", "Source fixtures used by component-level and integration tests."
    if parts[:5] == ("crates", "math-engines", "tests", "fixtures", "transformers"):
        category = parts[5] if len(parts) > 5 else "transformers"
        return f"Transformer fixtures · {category.title()}", "Transformer model and block fixtures used to verify engine behavior."
    raise ValueError(f"Uncategorized .math source: {path}")


def write_preview(output: Path, source: Path, published_source: Path) -> str:
    preview = output / "examples" / "view" / published_source.with_suffix(".html")
    preview.parent.mkdir(parents=True, exist_ok=True)
    relative_css = Path("site.css")
    relative_raw = Path("examples") / "source" / published_source
    css_href = Path(*([".."] * len(preview.relative_to(output).parent.parts))) / relative_css
    raw_href = Path(*([".."] * len(preview.relative_to(output).parent.parts))) / relative_raw
    code = html.escape(source.read_text(encoding="utf-8"))
    title = html.escape(source.name)
    original = html.escape(published_source.as_posix())
    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Source preview for {title}, a published Moqui Math .math example.">
  <title>{title} — Moqui Math example</title>
  <link rel="stylesheet" href="{html.escape(css_href.as_posix())}">
</head>
<body>
  <header class="topbar">
    <a class="brand" href="{html.escape(css_href.parent.joinpath('index.html').as_posix())}" aria-label="Moqui Math home"><span class="brand-mark">∑</span><span>moqui<span class="brand-light">-math</span></span></a>
    <nav aria-label="Example navigation"><a href="{html.escape(css_href.parent.joinpath('examples.html').as_posix())}">All examples</a><a class="nav-cta" href="{html.escape(raw_href.as_posix())}" download>Download .math ↧</a></nav>
  </header>
  <main class="source-preview">
    <p class="eyebrow">PUBLISHED .MATH SOURCE</p>
    <h1>{title}</h1>
    <p class="source-path">{original}</p>
    <pre><code>{code}</code></pre>
    <a class="text-link" href="{html.escape(css_href.parent.joinpath('examples.html').as_posix())}">← Back to all examples</a>
  </main>
  <footer><a class="brand" href="{html.escape(css_href.parent.joinpath('index.html').as_posix())}"><span class="brand-mark">∑</span><span>moqui<span class="brand-light">-math</span></span></a><span>Moqui Math · CC0-1.0</span><a href="#">Back to top ↑</a></footer>
</body>
</html>
"""
    preview.write_text(page, encoding="utf-8")
    return preview.relative_to(output).as_posix()


# Titles anchor each figure to its Markdown section, independent of document order.
FIGURES = {
    "docs/Architecture.md": [
        ("records", "How the computation is stored", "A definition has many scenarios. Follow one run to its result matrix and individual cells."),
        ("reactor", "How the computation is stored", "In the reactor model the pole calculation and transfer function share the same matrix A."),
        ("execution", "What actually executes", "Source, seed XML and existing records converge on one execution service."),
        ("geometry", "An actual vector space", "Coordinates, bases and metrics give a vector its geometric interpretation."),
        ("expressions", "A relation, a function", "Operands compose expressions. Measured functions can reference samples or a parent curve."),
        ("orchestration", "Category theory", "A morphism connects objects. Its implementation can refer to a transformation."),
        ("compliance", "moqui-compliance and offline applicability", "Application design · Compile reviewed clauses offline and retrieve relevant projections by product classification."),
    ],
    "plans/DimensionalAnalytics.md": [
        ("close", "Decisions and boundaries", "Proposed publication pipeline · A failed reconciliation keeps the previous revision active."),
        ("across", "Kimball patterns", "Drill across sales and production · Aggregate each process separately before aligning product and month."),
        ("query", "Replacing a reporting query", "SQL and tensor paths · Match the event selection, grouping keys and totals on both sides."),
        ("multiplicity", "Membership and multiplicity", "One membership, two sales · Existence and amount answer different questions."),
        ("backend", "Storage and execution", "Planned execution choices · The same declared result must survive a change of provider."),
    ],
}


def diagrams():
    for path, figures in FIGURES.items():
        doc = (ROOT / path).read_text(encoding="utf-8")
        blocks = list(re.finditer(r"^```mermaid\n(.*?)^```", doc, re.M | re.S))
        for (key, heading, caption), match in zip(figures, blocks, strict=True):
            section = re.findall(r"^#+ (.*)$", doc[:match.start()], re.M)[-1]
            if heading not in section:
                raise ValueError(f"{path}: unexpected diagram section {section} for {key}")
            yield key, caption, match[1].strip()


def render_figures(items, bundle, browser, directory):
    # Render once at build time. Published pages need no third-party JS or requests.
    data = bundle.read_bytes()
    if hashlib.sha256(data).hexdigest() != "d0830a6c05546e9edb8fe20a8f545f3e0dc7c4c3134d584bad9c13a99d7a71e0":
        raise ValueError("Expected the pinned Mermaid 11.12.2 distribution")
    from playwright.sync_api import sync_playwright
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        page = Path(tmp) / "render.html"
        (page.parent / "mermaid.js").write_bytes(data)
        sources = "".join(f'<pre id="{k}">{html.escape(src)}</pre>' for k, _, src in items)
        page.write_text("""<!doctype html><meta charset="utf-8"><script src="mermaid.js"></script>""" + sources + """
<script>
mermaid.initialize({startOnLoad:false, securityLevel:"strict", theme:"base",
    themeVariables:{fontFamily:"Arial, sans-serif",primaryColor:"#e1f3eb",primaryTextColor:"#142936",
        primaryBorderColor:"#167461",lineColor:"#355c61",secondaryColor:"#ffeed4",tertiaryColor:"#fafbf7"},
    flowchart:{htmlLabels:false,curve:"basis"}});
</script>""", encoding="utf-8")
        chrome = pw.chromium.launch(executable_path=shutil.which(browser) or browser)
        tab = chrome.new_page()
        tab.goto(page.as_uri())
        for key, _, _ in items:
            svg = tab.evaluate("""async key => {
                const source = document.getElementById(key).textContent;
                const result = await mermaid.render("diagram-" + key, source);
                return result.svg;
            }""", key).encode("utf-8")
            if b"<svg" not in svg or b"Syntax error" in svg:
                raise ValueError(f"Invalid diagram {key}")
            (directory / (key + ".svg")).write_bytes(svg)
        chrome.close()


def build_index(output, bundle, browser):
    template = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    items = list(diagrams())
    if bundle:
        render_figures(items, bundle, browser, output)
    for key, caption, source in items:
        title = html.escape(caption)
        diagram = (f'<a class="drawing" href="{key}.svg" aria-label="Open full-size diagram. {title}">'
                   f'<img src="{key}.svg" alt="{title}" loading="lazy"></a>') if bundle else ""
        figure = (f'<figure class="diagram">{diagram}<figcaption>{title}</figcaption>'
                  f'<details{"" if bundle else " open"}><summary>Mermaid source</summary>'
                  f'<pre><code>{html.escape(source)}</code></pre></details></figure>')
        if key in {"geometry", "expressions", "orchestration", "compliance", "reactor", "across", "backend"}:
            figure = f'<details class="topic"><summary>{title}</summary>{figure}</details>'
        slot = "{{" + key + "}}"
        if template.count(slot) != 1:
            raise ValueError(f"Expected one slot for {key}")
        template = template.replace(slot, figure)
    (output / "index.html").write_text(template, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "site")
    parser.add_argument("--mermaid-js", type=Path, help="Pinned Mermaid bundle for SVG rendering")
    parser.add_argument("--browser", default="google-chrome")
    args = parser.parse_args()
    output = args.output.resolve()
    build_root = (ROOT / "build").resolve()
    if output == build_root or build_root not in output.parents:
        parser.error(f"--output must be a dedicated directory below {build_root}")
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    build_index(output, args.mermaid_js, args.browser)
    for name in ("examples.html", "syntax.html", "guide.js", "site.css"):
        shutil.copy2(ROOT / "docs" / name, output / name)

    sources = sorted(
        source
        for source_root in SOURCE_ROOTS
        for source in (ROOT / source_root).rglob("*.math")
    )
    grouped: dict[str, tuple[str, str, list[str]]] = {}
    for source in sources:
        relative = source.relative_to(ROOT)
        name, description = group_for(relative)
        if name not in grouped:
            grouped[name] = (name, description, [])
        published_source = relative
        target = output / "examples" / "source" / published_source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        preview = write_preview(output, source, published_source)
        title = html.escape(source.stem.replace("_", " "))
        display_path = html.escape(relative.as_posix())
        search_text = html.escape(f"{source.stem} {relative.as_posix()}".lower(), quote=True)
        download = html.escape((Path("examples") / "source" / published_source).as_posix())
        grouped[name][2].append(
            f'''<article class="example-entry" data-search="{search_text}">
  <div class="example-entry-info"><strong>{title}</strong><code>{display_path}</code></div>
  <div class="example-entry-actions"><a href="{html.escape(preview)}">Preview ↗</a><a href="{download}" download>Download ↓</a></div>
</article>'''
        )

    template = (ROOT / "docs" / "examples.html").read_text(encoding="utf-8")
    template = template.replace("{{EXAMPLE_COUNT}}", str(len(sources)))
    sections = []
    for name, description, entries in grouped.values():
        sections.append(
            f'''<section class="example-group">
  <div class="example-group-heading"><div><h3>{html.escape(name)} <span>{len(entries)}</span></h3><p>{html.escape(description)}</p></div></div>
  <div class="example-entries">
{chr(10).join(entries)}
  </div>
</section>'''
        )
    if TEMPLATE not in template:
        raise ValueError(f"Missing catalog placeholder {TEMPLATE}")
    (output / "examples.html").write_text(
        template.replace(TEMPLATE, "\n".join(sections)), encoding="utf-8"
    )
    print(f"Built {output} with {len(sources)} published .math files in {len(grouped)} groups.")


if __name__ == "__main__":
    main()
