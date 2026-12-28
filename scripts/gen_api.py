"""Generate docs/api.html from pkg.generated.mbti files and `///` doc comments.

The output is deterministic so the Docs workflow can regenerate it and fail on
`git diff --exit-code`. Every public entry in every package's `.mbti` is listed
under its package section.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "docs" / "api.html"
HOME = ROOT / "docs" / "index.html"
TARGETS = ["wasm", "wasm-gc", "js", "native"]

PACKAGE_ORDER = ["", "env", "buffer", "algo", "offline", "mb", "marl", "auto", "laws"]
PACKAGE_NOTES = {
    "": "The root package re-exports the public environment, buffer, algorithm, offline, model-based, multi-agent and AutoRL entry points, plus one helper for building a linear policy.",
    "env": "Gymnasium-style spaces, environment contracts, benchmark tasks, vectorised stepping and Kleisli wrappers.",
    "buffer": "Replay storage, prioritised SumTree storage, N-step and HER buffers, rollout buffers and dataset bridges.",
    "algo": "Tabular learners, value-based agents, policy-gradient methods, continuous-control agents and safe RL helpers.",
    "offline": "Offline-RL actors, critics, reward models and loss terms on moonjax tensors.",
    "mb": "Model-based agents, world models, tree search and planning utilities.",
    "marl": "Multi-agent mixing, critics, leagues, equilibrium solvers and rating updates.",
    "auto": "Population-based training, hyper-parameter search, meta-RL adaptation and RL^2 policies.",
    "laws": "Pure invariants for ring buffers, SumTree shape, action bounds, mixing weights, clipping and truncation; proved with `moon prove`.",
}

FAVICON = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Cg transform=%22translate%2832 33.4%29%22%3E%3Cpath d=%22M6.20 -22.67 A 23.5 23.5 0 0 1 22.73 5.96%22 fill=%22none%22 stroke=%22%2333231a%22 stroke-width=%223.6%22 stroke-linecap=%22round%22/%3E%3Cpath d=%22M16.53 16.70 A 23.5 23.5 0 0 1 -16.53 16.70%22 fill=%22none%22 stroke=%22%2333231a%22 stroke-width=%223.6%22 stroke-linecap=%22round%22/%3E%3Cpath d=%22M-22.73 5.96 A 23.5 23.5 0 0 1 -6.20 -22.67%22 fill=%22none%22 stroke=%22%2333231a%22 stroke-width=%223.6%22 stroke-linecap=%22round%22/%3E%3Ccircle cx=%220.00%22 cy=%22-23.50%22 r=%226.4%22 fill=%22%23e4572e%22/%3E%3Ccircle cx=%2220.35%22 cy=%2211.75%22 r=%223.4%22 fill=%22none%22 stroke=%22%2333231a%22 stroke-width=%223.6%22/%3E%3Ccircle cx=%22-20.35%22 cy=%2211.75%22 r=%223.4%22 fill=%22none%22 stroke=%22%2333231a%22 stroke-width=%223.6%22/%3E%3Cpath d=%22M0.00 -14.60 L12.64 -7.30 L12.64 7.30 L0.00 14.60 L-12.64 7.30 L-12.64 -7.30 Z%22 fill=%22none%22 stroke=%22%2333231a%22 stroke-width=%224.4%22 stroke-linejoin=%22round%22/%3E%3Cpath d=%22M0 0 L-12.64 -7.30 M0 0 L12.64 -7.30 M0 0 L0.00 14.60%22 fill=%22none%22 stroke=%22%2333231a%22 stroke-width=%224.4%22 stroke-linecap=%22round%22/%3E%3C/g%3E%3C/svg%3E"
)

LOGO = (
    '<svg viewBox="0 0 64 64" aria-hidden="true"><g transform="translate(32 33.4)"><path d="M5.20 -22.92 A 23.5 23.5 0 0 1 22.45 6.96" fill="none" stroke="var(--ink)" stroke-width="2.2" stroke-linecap="round"/><path d="M17.25 15.96 A 23.5 23.5 0 0 1 -17.25 15.96" fill="none" stroke="var(--ink)" stroke-width="2.2" stroke-linecap="round"/><path d="M-22.45 6.96 A 23.5 23.5 0 0 1 -5.20 -22.92" fill="none" stroke="var(--ink)" stroke-width="2.2" stroke-linecap="round"/><circle cx="0.00" cy="-23.50" r="4.5" fill="var(--accent)"/><circle cx="20.35" cy="11.75" r="3.4" fill="none" stroke="var(--ink)" stroke-width="2.2"/><circle cx="-20.35" cy="11.75" r="3.4" fill="none" stroke="var(--ink)" stroke-width="2.2"/><path d="M0.00 -13.80 L11.95 -6.90 L11.95 6.90 L0.00 13.80 L-11.95 6.90 L-11.95 -6.90 Z" fill="none" stroke="var(--ink)" stroke-width="2.8" stroke-linejoin="round"/><path d="M0 0 L-11.95 -6.90 M0 0 L11.95 -6.90 M0 0 L0.00 13.80" fill="none" stroke="var(--ink)" stroke-width="2.8" stroke-linecap="round"/></g></svg>'
)


PREFIX = re.compile(
    r"^pub(?P<open>\((?:all|open)\))?\s+(?P<kind>fn|struct|enum|trait|type|impl|using)\b"
)
NAME_PATTERNS = {
    "fn": re.compile(
        r"^pub(?P<open>\([a-z]+\))?\s+fn(?:\[[^\]]*\])?\s+([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)?)"
    ),
    "struct": re.compile(
        r"^pub(?P<open>\([a-z]+\))?\s+struct\s+([A-Za-z_][A-Za-z0-9_]*)"
    ),
    "enum": re.compile(
        r"^pub(?P<open>\([a-z]+\))?\s+enum\s+([A-Za-z_][A-Za-z0-9_]*)"
    ),
    "trait": re.compile(
        r"^pub(?P<open>\([a-z]+\))?\s+trait\s+([A-Za-z_][A-Za-z0-9_]*)"
    ),
    "type": re.compile(
        r"^pub(?P<open>\([a-z]+\))?\s+type\s+([A-Za-z_][A-Za-z0-9_]*)"
    ),
}


def doc_map(pkg_dir: Path) -> dict[str, str]:
    """Map declaration keys (``name`` or ``Type::method``) to doc text."""
    docs: dict[str, str] = {}
    pending: list[str] = []
    for path in sorted(pkg_dir.glob("*.mbt")):
        if path.name.endswith(("_test.mbt", "_wbtest.mbt")):
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line == "///|":
                pending = []
                continue
            if line.startswith("///"):
                text = line[3:]
                if text.startswith(" "):
                    text = text[1:]
                pending.append(text.rstrip())
                continue
            if line == "":
                continue
            if line.startswith("#derive"):
                continue
            if line.startswith("pub ") or line.startswith("pub("):
                if pending:
                    match = None
                    for pattern in NAME_PATTERNS.values():
                        match = pattern.match(line)
                        if match:
                            break
                    if match:
                        docs[match.group(2)] = "\n".join(pending).strip()
                pending = []
                continue
            pending = []
    return docs


def read_mbti(pkg: str) -> tuple[str, list[tuple[str, list[str]]]]:
    path = SRC / "pkg.generated.mbti" if pkg == "" else SRC / pkg / "pkg.generated.mbti"
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    match = re.search(r'^package "([^"]+)"', text, re.M)
    package_name = match.group(1) if match else pkg

    sections: dict[str, list[str]] = {}
    current = ""
    for line in text.splitlines():
        header = re.match(r"^//\s+(\w[\w ]*)$", line.strip())
        if header:
            current = header.group(1)
            sections.setdefault(current, [])
            continue
        if current == "" or line.startswith("//"):
            continue
        sections[current].append(line.rstrip())

    blocks: list[tuple[str, list[str]]] = []
    for section_name in ("Values", "Errors", "Types and methods", "Type aliases", "Traits"):
        lines = sections.get(section_name, [])
        current_block: list[str] = []
        depth = 0

        def flush() -> None:
            nonlocal current_block
            if current_block:
                blocks.append((section_name, current_block))
                current_block = []

        for line in lines:
            stripped = line.strip()
            if stripped == "":
                continue
            top_level = line == stripped and not line.startswith(" ")
            if top_level and depth == 0 and (line.startswith("pub ") or line.startswith("pub(") or line.startswith("#derive")):
                if line.startswith("#derive"):
                    flush()
                    current_block = [line]
                    continue
                if current_block and all(item.startswith("#derive") for item in current_block):
                    current_block.append(line)
                else:
                    flush()
                    current_block = [line]
            else:
                if not current_block:
                    current_block = [line]
                else:
                    current_block.append(line)
            depth += line.count("{") - line.count("}")
        flush()
    return package_name, blocks


def classify(section: str, block: list[str]) -> dict:
    decl_index = 0
    for i, line in enumerate(block):
        if not line.startswith("#"):
            decl_index = i
            break
    decl = block[decl_index].strip()
    kind = "function"
    name = ""
    match = None
    for candidate in ("fn", "struct", "enum", "trait", "type"):
        pattern = NAME_PATTERNS[candidate]
        match = pattern.match(decl)
        if match:
            name = match.group(2)
            if candidate == "fn":
                kind = "method" if "::" in name else "function"
            elif candidate == "struct":
                kind = "struct"
            elif candidate == "enum":
                kind = "enum"
            elif candidate == "trait":
                kind = "trait"
            else:
                kind = "type"
            break
    if name == "" and decl.startswith("pub impl"):
        kind = "impl"
        name = decl.replace("pub impl ", "", 1)
    if name == "" and decl.startswith("pub using"):
        kind = "re-export"
        inner = re.search(r"\{\s*(?:type|trait)\s+([A-Za-z_][A-Za-z0-9_]*)", decl)
        name = inner.group(1) if inner else decl
    return {
        "section": section,
        "kind": kind,
        "name": name,
        "decl": decl,
        "text": "\n".join(block),
        "decl_index": decl_index,
    }


def lookup_doc(item: dict, docs: dict[str, str]) -> str:
    if item["kind"] in ("function", "method"):
        if item["name"] in docs:
            return docs[item["name"]]
        if "::" in item["name"]:
            owner, method = item["name"].split("::", 1)
            for key in (f"{owner}::{method}", method):
                if key in docs:
                    return docs[key]
    if item["kind"] in ("struct", "enum", "trait", "type"):
        if item["name"] in docs:
            return docs[item["name"]]
    if item["kind"] == "re-export" and item["name"] in docs:
        return docs[item["name"]]
    return ""


def inline_code(text: str) -> str:
    escaped = html.escape(text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)


def render_item(item: dict, docs: dict[str, str], pkg_key: str, index: int) -> str:
    doc = lookup_doc(item, docs)
    anchor = f"{pkg_key or 'root'}-{index}"
    doc_html = ""
    if doc:
        paragraphs = []
        for para in doc.split("\n\n"):
            text = " ".join(line.strip() for line in para.splitlines()).strip()
            if text:
                paragraphs.append(f"<p>{inline_code(text)}</p>")
        if paragraphs:
            doc_html = '<div class="doc">' + "".join(paragraphs) + "</div>"
    text = html.escape(item["text"])
    name = html.escape(item["name"])
    kind = html.escape(item["kind"])
    show_name = item["kind"] not in ("impl", "re-export")
    heading = f'<h3>{name}</h3>' if show_name else f"<h3>{name}</h3>"
    return (
        f'<article class="sym" id="{anchor}">'
        f'<div class="sym-name">{heading}<span class="sym-kind">{kind}</span>'
        f'<a class="sym-anchor" href="#{anchor}" aria-label="Permalink">#</a></div>'
        f'<pre class="sig">{text}</pre>'
        f"{doc_html}</article>"
    )


def render_package(pkg_key: str, package_name: str, blocks: list[tuple[str, list[str]]], docs: dict[str, str]) -> str:
    section_labels = {
        "Values": "Values",
        "Errors": "Errors",
        "Types and methods": "Types and methods",
        "Type aliases": "Type aliases",
        "Traits": "Traits",
    }
    anchor = "pkg-" + (pkg_key if pkg_key else "root")
    parts = [
        f'<section class="api-pkg" id="{anchor}">',
        '<div class="api-pkg-head">',
        f"<h2>{html.escape(package_name)}</h2>",
        f'<span id="{anchor}-kind">package</span>',
        "</div>",
        f'<p class="api-pkg-desc">{inline_code(PACKAGE_NOTES.get(pkg_key, ""))}</p>',
    ]
    current_section = None
    item_index = 0
    for section, block in blocks:
        if section != current_section:
            if section != "Values" or item_index > 0:
                parts.append(f'<div class="api-kinds">{section_labels.get(section, section)}</div>')
            current_section = section
        item = classify(section, block)
        parts.append(render_item(item, docs, pkg_key, item_index))
        item_index += 1
    if not blocks:
        parts.append('<p class="api-pkg-desc">This package has no public entries.</p>')
    parts.append("</section>")
    return "\n".join(parts)


def figures() -> dict[str, int]:
    entries = 0
    for pkg_key in PACKAGE_ORDER:
        _name, blocks = read_mbti(pkg_key)
        entries += len(blocks)
    return {"packages": len(PACKAGE_ORDER), "entries": entries, "targets": len(TARGETS)}


def sync_home_figures(text: str) -> str:
    for key, value in figures().items():
        pattern = re.compile(r'(<b\s+data-figure="' + key + r'">)\d+(</b>)')
        if not pattern.search(text):
            raise SystemExit(f"docs/index.html: missing data-figure marker for {key}")
        text = pattern.sub(lambda m: m.group(1) + str(value) + m.group(2), text)
    return text


def build() -> str:
    packages = []
    for pkg_key in PACKAGE_ORDER:
        pkg_dir = SRC if pkg_key == "" else SRC / pkg_key
        package_name, blocks = read_mbti(pkg_key)
        docs = doc_map(pkg_dir)
        if pkg_key == "":
            for other in PACKAGE_ORDER[1:]:
                for key, value in doc_map(SRC / other).items():
                    docs.setdefault(key, value)
        packages.append((pkg_key, package_name, blocks, docs))

    nav_links = []
    for pkg_key, package_name, _blocks, _docs in packages:
        short = package_name.replace("moonbitstack/moonrl", "moonrl") or "moonrl"
        nav_links.append(f'<a href="#pkg-{pkg_key or "root"}">{html.escape(short)}</a>')

    sections = [
        render_package(pkg_key, package_name, blocks, docs)
        for pkg_key, package_name, blocks, docs in packages
    ]
    entry_count = sum(len(blocks) for _pkg, _name, blocks, _docs in packages)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>API reference — moonrl</title>
<meta name="description" content="Complete API reference for moonrl: environments, replay buffers, GAE, PPO/DQN losses, AutoRL and offline losses.">
<link rel="icon" href="{FAVICON}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@300;400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="assets/api.css">
<link rel="stylesheet" href="assets/site.css">
<script src="assets/site.js" defer></script>
</head>
<body>
<a class="skip-link" href="#main">Skip to content</a>
<div class="wrap">
  <header class="site-head">
    <a class="brand" href="index.html">{LOGO} <span>moonrl</span></a>
    <nav class="site-nav" aria-label="Primary">
      <a href="index.html">Overview</a>
      <a href="guide.html">Guide</a>
      <a href="api.html" class="on" aria-current="page">API</a>
      <a href="demo.html">Demo</a>
      <a href="https://github.com/moonbitstack/moonrl" class="is-external" target="_blank" rel="noopener">GitHub</a>
    </nav>
    <button class="theme-toggle" id="theme-toggle" type="button" aria-label="Toggle color theme"><span class="theme-mark" aria-hidden="true"></span><span class="theme-word">Light</span></button>
  </header>

  <main id="main">
    <section class="api-head">
      <div>
        <p class="eyebrow">Reference · generated from pkg.generated.mbti and source docs</p>
        <h1 class="display">API <em>reference.</em></h1>
      </div>
      <p class="api-meta">{len(packages)} packages · {entry_count} public entries<br>Regenerated by <code>scripts/gen_api.py</code>.</p>
    </section>

    <div class="api-layout">
      <nav class="api-nav" aria-label="Packages">
        {''.join(nav_links)}
      </nav>
      <div class="api-body">
{''.join(sections)}
      </div>
    </div>

    <footer class="site-foot">
      <span>moonrl — reinforcement learning in MoonBit</span>
      <div class="foot-links">
        <a href="index.html">Overview</a>
        <a href="guide.html">Guide</a>
        <a href="demo.html">Demo</a>
        <a href="https://github.com/moonbitstack/moonrl" target="_blank" rel="noopener">GitHub</a>
        <a href="https://mooncakes.io/docs/moonbitstack/moonrl" target="_blank" rel="noopener">mooncakes</a>
      </div>
    </footer>
  </main>
</div>
</body>
</html>
"""


def main() -> None:
    OUT.write_text(build().replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    if HOME.exists():
        HOME.write_text(
            sync_home_figures(HOME.read_text(encoding="utf-8")).replace("\r\n", "\n"),
            encoding="utf-8",
            newline="\n",
        )
        print(f"synced {HOME.relative_to(ROOT).as_posix()}")
    print(f"wrote {OUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
