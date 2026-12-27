"""Check local Markdown links and heading anchors using only the standard library."""
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
pages = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")])
headings = {}
links = []
errors = []

for page in pages:
    path = page.relative_to(ROOT)
    ids = set()
    headings[path] = ids
    fence = None
    for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith(("```", "~~~")):
            if not fence:
                fence = line[:3]
            elif line.startswith(fence):
                fence = None
            continue
        if fence:
            continue
        if re.match(r"^#{1,6} ", line):
            title = line.lstrip("# ").strip().lower()
            base = re.sub(r"[^\w\s-]", "", title).replace(" ", "-")
            anchor, count = base, 0
            while anchor in ids:
                count += 1
                anchor = f"{base}-{count}"
            ids.add(anchor)
        for link in re.findall(r"\]\(([^)]+)\)", line):
            url = urlsplit(link)
            if not url.scheme and not url.netloc:
                links.append((page, number, url))
    if fence:
        errors.append(f"{path}: unclosed code block")

for page, number, url in links:
    path = unquote(url.path)
    target = (page.parent / path).resolve() if path else page
    try:
        relative = target.relative_to(ROOT)
    except ValueError:
        relative = None
    if relative is None or not target.exists():
        errors.append(f"{page.relative_to(ROOT)}:{number}: missing local target {url.geturl()}")
    elif url.fragment and relative in headings and unquote(url.fragment) not in headings[relative]:
        errors.append(f"{page.relative_to(ROOT)}:{number}: missing heading {url.geturl()}")

if errors:
    raise SystemExit("\n".join(errors))
print(f"Checked {len(links)} local links across {len(pages)} Markdown files.")
