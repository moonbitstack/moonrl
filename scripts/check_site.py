"""Static checks for the moonrl documentation site.

Checks the five-piece site contract without a browser: required pages and
assets, header/footer repository links, English-only static pages, custom
scrollbar rules, interaction guards in the stylesheet, complete API coverage
against every `pkg.generated.mbti`, and the Docs workflow wiring.

Usage: python scripts/check_site.py
"""

from __future__ import annotations

import html
import re
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_api  # noqa: E402

DOCS = ROOT / "docs"
PAGES = ["index.html", "guide.html", "api.html", "demo.html"]
REPO_URL = "https://github.com/moonbitstack/moonrl"
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

failures: list[str] = []


def fail(message: str) -> None:
    failures.append(message)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def mark_geometry(svg: str) -> tuple[str, ...]:
    """Geometry fingerprint of a mark: every path and circle coordinate in order."""
    return tuple(re.findall(r'\b(?:d|cx|cy|r)="([^"]+)"', svg))


def logo_geometry() -> tuple[str, ...]:
    logo_path = DOCS / "assets" / "logo.svg"
    return mark_geometry(read(logo_path)) if logo_path.exists() else ()


def check_required_files() -> None:
    for name in PAGES:
        if not (DOCS / name).exists():
            fail(f"missing docs/{name}")
    for asset in ("site.css", "api.css", "demo.css", "site.js", "logo.svg"):
        if not (DOCS / "assets" / asset).exists():
            fail(f"missing docs/assets/{asset}")
    if not (ROOT / "scripts" / "check_snippets.py").exists():
        fail("missing scripts/check_snippets.py")
    if not (ROOT / ".github" / "workflows" / "docs.yml").exists():
        fail("missing .github/workflows/docs.yml")


def check_pages() -> None:
    for name in PAGES:
        path = DOCS / name
        if not path.exists():
            continue
        text = read(path)
        if '<html lang="en">' not in text:
            fail(f"{name}: missing <html lang=\"en\">")
        if not re.search(r'<meta\s+name="viewport"[^>]*width=device-width', text):
            fail(f"{name}: missing viewport meta")
        if not re.search(r'<link\s+rel="icon"[^>]*href="data:image/svg\+xml,[^"]*xmlns=', text):
            fail(f"{name}: favicon data URI missing xmlns")
        else:
            icon = re.search(r'<link\s+rel="icon"[^>]*href="([^"]+)"', text).group(1)
            if "xmlns='" not in icon or 'xmlns="' in icon:
                fail(f"{name}: favicon data URI must use single-quoted xmlns attribute")
            decoded = urllib.parse.unquote(icon)
            for token in ("viewBox='0 0 64 64'", "translate(32 33.4)", "#e4572e", "A 23.5 23.5"):
                if token not in decoded:
                    fail(f"{name}: favicon should be the three-arc cube mark (missing {token!r})")
        brand = re.search(r'<a class="brand"[^>]*>\s*(<svg[^>]*>.*?</svg>)', text, re.S)
        if not brand:
            fail(f"{name}: brand mark missing")
        elif mark_geometry(brand.group(1)) != logo_geometry():
            fail(f"{name}: brand mark geometry differs from docs/assets/logo.svg")
        if 'href="assets/site.css"' not in text:
            fail(f"{name}: missing site stylesheet link")
        if name == "api.html" and 'href="assets/api.css"' not in text:
            fail("api.html: missing api stylesheet link")
        if name == "demo.html" and 'href="assets/demo.css"' not in text:
            fail("demo.html: missing demo stylesheet link")
        if 'src="assets/site.js"' not in text:
            fail(f"{name}: missing site script")
        for label in ("index.html", "guide.html", "api.html", "demo.html"):
            if label not in text:
                fail(f"{name}: no link to {label}")
        if text.count(REPO_URL) < 2:
            fail(f"{name}: repository URL should appear in both header and footer")
        if 'id="theme-toggle"' not in text:
            fail(f"{name}: missing day/night theme toggle")
        if "data-zh" in text:
            fail(f"{name}: bilingual attributes are not used")
        match = CJK.search(text)
        if match:
            fail(f"{name}: unexpected CJK text {match.group(0)!r}")
    index_path = DOCS / "index.html"
    if index_path.exists():
        index = read(index_path)
        if "assets/logo.svg" not in index:
            fail("index.html: must reference assets/logo.svg")
        if not re.search(r'<pre data-lang="mbt"', index):
            fail("index.html: quick-start MoonBit block missing")


def check_assets() -> None:
    css_path = DOCS / "assets" / "site.css"
    js_path = DOCS / "assets" / "site.js"
    if not css_path.exists() or not js_path.exists():
        return
    css = read(css_path)
    js = read(js_path)

    if "user-select: none" not in css:
        fail("site.css: default user-select none missing")
    if "user-select: text" not in css:
        fail("site.css: text selection for code/inputs missing")
    if "font-variant-ligatures: no-contextual" not in css:
        fail("site.css: contextual ligatures must be disabled")
    if "prefers-reduced-motion: reduce" not in css:
        fail("site.css: reduced-motion media query missing")
    if "::-webkit-scrollbar" not in css:
        fail("site.css: custom webkit scrollbar rules missing")
    if "@supports not selector(::-webkit-scrollbar)" not in css:
        fail("site.css: standard scrollbar fallback must sit inside @supports not")
    if "scrollbar-width" not in js and "matchMedia" not in js:
        fail("site.js: appears empty")

    # Standard scrollbar properties are only allowed inside the @supports not block.
    without_fallback = remove_nested_block(css, "@supports not selector(::-webkit-scrollbar)")
    if "scrollbar-width" in without_fallback or "scrollbar-color" in without_fallback:
        fail("site.css: scrollbar-width / scrollbar-color outside @supports not selector(::-webkit-scrollbar)")

    # Single-sided borders must not carry rounded corners.
    for block in re.findall(r"\{([^{}]*)\}", css):
        if re.search(r"border-(left|top)\s*:", block) and "border-radius" in block:
            fail("site.css: single-sided border combined with border-radius")

    for token in ("dragstart", "ctrlKey", "metaKey", "closest(\"pre\")"):
        if token not in js:
            fail(f"site.js: interaction guard missing {token}")
    if "scheduled" in js or "timeZone" in js:
        fail("site.js: theme must stay a simple light/dark toggle without schedules or time zones")
    if "localStorage" in js:
        fail("site.js: should not persist theme across sessions")
    if "prefers-color-scheme" not in js:
        fail("site.js: initial theme should follow prefers-color-scheme")

    logo_path = DOCS / "assets" / "logo.svg"
    if logo_path.exists():
        logo = read(logo_path)
        for token in ('viewBox="0 0 64 64"', 'aria-label="moonrl"', "prefers-color-scheme: dark"):
            if token not in logo:
                fail(f"logo.svg: missing {token}")
        if logo.count('class="arc"') != 3:
            fail("logo.svg: expected three equal arcs around the cube")
        if logo.count('class="node"') != 2 or logo.count('class="dot"') != 1:
            fail("logo.svg: expected two hollow nodes and one accent node")

    # The solid-cube cameo lives in site.js; keep its contract checked.
    if "CAMEO_RATE = 0.2" not in js:
        fail("site.js: solid-cube cameo should roll at 20%")
    for token in ("sessionStorage", "CAMEO_MARK", "<polygon", '"solid-cube"'):
        if token not in js:
            fail(f"site.js: cameo guard missing {token!r}")


def remove_nested_block(text: str, marker: str) -> str:
    """Remove every brace-balanced block that starts at the given marker."""
    out = text
    while True:
        start = out.find(marker)
        if start == -1:
            return out
        brace = out.find("{", start)
        if brace == -1:
            return out
        depth = 0
        end = len(out)
        for i in range(brace, len(out)):
            if out[i] == "{":
                depth += 1
            elif out[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        out = out[:start] + out[end:]


def check_api() -> None:
    api_path = DOCS / "api.html"
    if not api_path.exists():
        return
    api_text = read(api_path)
    if api_text != gen_api.build():
        fail("docs/api.html is out of date; run python scripts/gen_api.py")

    expected: list[tuple[str, str, str]] = []
    for pkg in gen_api.PACKAGE_ORDER:
        _name, blocks = gen_api.read_mbti(pkg)
        for section, block in blocks:
            item = gen_api.classify(section, block)
            expected.append((pkg or "root", item["kind"], item["name"]))

    sections = re.split(r'<section class="api-pkg" id="pkg-([^"]+)">', api_text)
    actual: list[tuple[str, str, str]] = []
    if len(sections) > 1:
        for i in range(1, len(sections), 2):
            pkg = sections[i]
            content = sections[i + 1].split("</section>")[0]
            for name, kind in re.findall(
                r'<h3>([^<]*)</h3><span class="sym-kind">([^<]*)</span>', content
            ):
                actual.append((pkg, html.unescape(kind), html.unescape(name)))

    if expected != actual:
        missing = [item for item in expected if item not in actual]
        extra = [item for item in actual if item not in expected]
        if missing:
            fail(f"api.html: missing public entries: {missing[:5]}")
        if extra:
            fail(f"api.html: unexpected entries: {extra[:5]}")
        if not missing and not extra:
            fail("api.html: entry order differs from pkg.generated.mbti order")

    if set(pkg for pkg, _kind, _name in expected) - set(pkg for pkg, _kind, _name in actual):
        fail("api.html: package sections missing")
    if "scripts/gen_api.py" in api_text:
        fail("api.html: internal generator script name should not appear in published copy")
    if "Targets: wasm, wasm-gc, js, native." not in api_text:
        fail("api.html: missing target summary")

    index_path = DOCS / "index.html"
    index_text = read(index_path) if index_path.exists() else ""
    for key, value in gen_api.figures().items():
        if f'data-figure="{key}">{value}</b>' not in index_text:
            fail(f"index.html: figure {key} should be {value}; run python scripts/gen_api.py")
    for marker in (
        'import("./engine/moonrl.js")',
        'id="home-live-path"',
        'id="home-ep"',
        'id="home-step"',
    ):
        if marker not in index_text:
            fail(f"index.html: missing live engine marker {marker}")


def check_demo() -> None:
    demo_path = DOCS / "demo.html"
    if not demo_path.exists():
        return
    demo = read(demo_path)
    for marker in (
        'import("./engine/moonrl.js")',
        "moonrl_boot",
        "moonrl_ppo_step",
        "moonrl_ppo_reset",
        "moonrl_dqn_train",
        "moonrl_dqn_reset",
        "moonrl_sample",
        'id="tab-ppo"',
        'id="tab-dqn"',
        'id="btn-step"',
        'id="btn-run"',
        'id="btn-reset"',
        'id="btn-sample"',
        'id="curve-path"',
        'id="ppo-arc"',
        'id="ppo-vel"',
        'id="dqn-cells"',
        "q_max",
        "q_best",
    ):
        if marker not in demo:
            fail(f"docs/demo.html: missing {marker}")
    if not (ROOT / "src" / "examples" / "browser" / "moon.pkg").exists():
        fail("missing src/examples/browser/moon.pkg")
    if not (ROOT / "src" / "examples" / "browser" / "engine.mbt").exists():
        fail("missing src/examples/browser/engine.mbt")


def check_ignores_and_workflow() -> None:
    gitignore = read(ROOT / ".gitignore") if (ROOT / ".gitignore").exists() else ""
    if "docs/engine/" not in gitignore:
        fail(".gitignore: docs/engine/ must be ignored")
    moonignore = read(ROOT / ".moonignore") if (ROOT / ".moonignore").exists() else ""
    if "src/examples/" not in moonignore:
        fail(".moonignore: src/examples/ must be ignored")
    workflow_path = ROOT / ".github" / "workflows" / "docs.yml"
    if workflow_path.exists():
        workflow = read(workflow_path)
        if not re.search(r"^name:\s*Docs\s*$", workflow, re.M):
            fail("docs.yml: workflow name must be Docs")
        for token in (
            "ubuntu-26.04",
            "actions/configure-pages@v6",
            "actions/upload-pages-artifact@v5",
            "actions/deploy-pages@v5",
            "scripts/gen_api.py",
            "scripts/check_snippets.py",
            "scripts/check_site.py",
            "moon build --target js --release src/examples/browser",
            "docs/engine/moonrl.js",
            "git diff --exit-code",
        ):
            if token not in workflow:
                fail(f"docs.yml: missing {token}")
        if "gh-pages" in workflow:
            fail("docs.yml: should deploy via Pages actions, not gh-pages")
    if (ROOT / "docs" / ".nojekyll").exists():
        fail("docs/.nojekyll should not be present")


def check_readme() -> None:
    readme_path = ROOT / "README.md"
    if not readme_path.exists():
        fail("missing README.md")
        return
    readme = read(readme_path)
    if "assets/logo.svg" not in readme and "docs/assets/logo.svg" not in readme:
        fail("README.md: logo asset not referenced")
    for url in (
        "https://moonbitstack.github.io/moonrl/",
        "https://moonbitstack.github.io/moonrl/guide.html",
        "https://moonbitstack.github.io/moonrl/api.html",
        "https://moonbitstack.github.io/moonrl/demo.html",
        "https://mooncakes.io/docs/moonbitstack/moonrl",
    ):
        if url not in readme:
            fail(f"README.md: missing entry {url}")


def main() -> int:
    check_required_files()
    check_pages()
    check_assets()
    check_api()
    check_demo()
    check_ignores_and_workflow()
    check_readme()
    if failures:
        for message in failures:
            print(f"check_site: {message}")
        return 1
    print("check_site: pages, assets, API coverage and workflow wiring are consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
