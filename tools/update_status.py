"""Regenerate the "Verified repo status" block in docs/index.html from real local data.

It runs the pytest suite (JUnit XML), lists the repository files (``git ls-files`` when
available, so .gitignore is respected), reads the version from pyproject.toml and
checks for the release tag.  Everything between ``<!-- STATUS:BEGIN -->`` and
``<!-- STATUS:END -->`` is replaced.  Nothing is typed by hand.

    python tools/update_status.py
"""

from __future__ import annotations

import datetime as _dt
import html
import os
import platform
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "index.html"
BEGIN, END = "<!-- STATUS:BEGIN -->", "<!-- STATUS:END -->"
SKIP_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", "build", "dist", "output"}


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def repo_files() -> list[Path]:
    listed = _git("ls-files", "--cached", "--others", "--exclude-standard")
    if listed:
        return sorted(ROOT / p for p in listed.splitlines() if (ROOT / p).is_file())
    files = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        files += [Path(dirpath) / f for f in filenames if not f.endswith((".pyc", ".pyo"))]
    return sorted(files)


def run_tests() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        xml_path = Path(tmp) / "junit.xml"
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={xml_path}"],
                              cwd=ROOT, capture_output=True, text=True)
        tail = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1:] or ["(no output)"]
        per_file: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        totals = defaultdict(int)
        duration = 0.0
        if xml_path.exists():
            tree = ET.parse(xml_path)
            for suite in tree.iter("testsuite"):
                duration += float(suite.get("time", 0))
            for case in tree.iter("testcase"):
                cls = case.get("classname", "")
                name = case.get("file") or (cls.replace(".", "/") + ".py" if cls else "?")
                if name.startswith("src/") or "mechsimpy" in name:
                    name = "doctests: " + name.split("/")[-1].replace(".py", "") + ".py"
                outcome = "passed"
                for tag in ("failure", "error", "skipped"):
                    if case.find(tag) is not None:
                        outcome = {"failure": "failed", "error": "errors"}.get(tag, tag)
                per_file[name][outcome] += 1
                totals[outcome] += 1
    return {"returncode": proc.returncode, "summary": tail[0].strip("= ").strip(),
            "per_file": per_file, "totals": totals, "duration": duration}


def version() -> str:
    m = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)
    return m.group(1) if m else "unknown"


def build_block() -> str:
    e = html.escape
    ver = version()
    tests = run_tests()
    files = repo_files()
    now = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    head = _git("rev-parse", "--short", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD") if head else None
    tag = f"v{ver}"
    has_tag = bool(_git("tag", "--list", tag))
    t = tests["totals"]
    ok = tests["returncode"] == 0 and t.get("failed", 0) == 0 and t.get("errors", 0) == 0
    icon = "ok" if ok else "warn"
    total = sum(t.values())
    git_txt = (f"branch <code>{e(branch)}</code> @ <code>{e(head)}</code>" if head
               else "repository initialised, no commits yet" if (ROOT / ".git").exists()
               else "not a git repository yet")
    tag_txt = (f"<code>{e(tag)}</code> tagged locally" if has_tag
               else f"<code>{e(tag)}</code>: version set in <code>pyproject.toml</code>, git tag not created yet")

    rows = []
    for name in sorted(tests["per_file"]):
        c = tests["per_file"][name]
        rows.append(f"<tr><td><code>{e(name)}</code></td><td class=num>{c.get('passed', 0)}</td>"
                    f"<td class=num>{c.get('failed', 0) + c.get('errors', 0)}</td>"
                    f"<td class=num>{c.get('skipped', 0)}</td></tr>")
    frows = []
    tot_lines = tot_bytes = 0
    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        data = f.read_bytes()
        lines = data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
        tot_lines += lines
        tot_bytes += len(data)
        note = " <span class=muted>(before this block)</span>" if rel == "docs/index.html" else ""
        frows.append(f"<tr><td><code>{e(rel)}</code>{note}</td><td class=num>{lines:,}</td>"
                     f"<td class=num>{len(data) / 1024:,.1f}</td></tr>")

    pill = ('<span class="pill ' + icon + '">' +
            ("<svg viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.5\" "
             "stroke-linecap=\"round\" stroke-linejoin=\"round\"><circle cx=\"12\" cy=\"12\" r=\"10\"/>"
             "<path d=\"m8 12 3 3 5-6\"/></svg>" if ok else
             "<svg viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2.5\" "
             "stroke-linecap=\"round\" stroke-linejoin=\"round\"><path d=\"M12 3 2 21h20L12 3z\"/>"
             "<path d=\"M12 10v5M12 18h.01\"/></svg>") +
            f"<span>pytest: {e(tests['summary'])}</span></span>")

    return f"""
  <div class="status-line">{pill}</div>
  <dl class="kv">
    <dt>Generated</dt><dd>{e(now)} by <code>tools/update_status.py</code></dd>
    <dt>Version</dt><dd><code>{e(ver)}</code> · release {tag_txt}</dd>
    <dt>Git</dt><dd>{git_txt}</dd>
    <dt>Test run</dt><dd>{total} tests ({t.get('passed', 0)} passed, {t.get('failed', 0) + t.get('errors', 0)} failed,
      {t.get('skipped', 0)} skipped) in {tests['duration']:.2f} s on Python {e(platform.python_version())}
      ({e(platform.system())} {e(platform.machine())})</dd>
  </dl>
  <details class="data" open><summary>Tests by file</summary><div class="tbl-wrap"><table class="tbl">
    <thead><tr><th>File</th><th class=num>Passed</th><th class=num>Failed</th><th class=num>Skipped</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div></details>
  <details class="data"><summary>Repository files ({len(files)} files, {tot_lines:,} lines, {tot_bytes / 1024:,.1f} KiB)</summary>
    <div class="tbl-wrap"><table class="tbl">
    <thead><tr><th>Path</th><th class=num>Lines</th><th class=num>KiB</th></tr></thead>
    <tbody>{''.join(frows)}</tbody></table></div></details>
"""


def main() -> int:
    text = DOC.read_text(encoding="utf-8")
    i, j = text.find(BEGIN), text.find(END)
    if i < 0 or j < i:
        print("status markers not found in docs/index.html", file=sys.stderr)
        return 1
    block = build_block()
    DOC.write_text(text[: i + len(BEGIN)] + block + text[j:], encoding="utf-8", newline="\n")
    print("Updated", DOC.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
