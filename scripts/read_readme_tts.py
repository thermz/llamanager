#!/usr/bin/env python3
"""Read the prose paragraphs of README.md aloud with tts_speak.

Each paragraph is synthesized and played as its own ephemeral audio clip (no -o file),
sequentially; the next paragraph starts only after the previous playback has finished.

Usage:
    scripts/read_readme_tts.py [--readme PATH] [--dry-run] [--limit N]

Voice: English, vocoder_scientist preset. Fenced code blocks, headings, tables and
horizontal rules are skipped; bullet items are read as separate paragraphs.
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path


def clean_inline(text: str) -> str:
    # Images/links: keep their visible text.
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    # Inline code and emphasis markers.
    text = text.replace("`", "")
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"\*([^*\n]+)\*", r"\1", text)
    # Collapse whitespace.
    return re.sub(r"\s+", " ", text).strip()


def extract_paragraphs(readme: str) -> list[str]:
    lines = readme.splitlines()
    paragraphs: list[str] = []
    block: list[str] = []
    in_fence = False
    fence_char = ""

    def flush_block() -> None:
        nonlocal block
        if not block:
            return
        # A list block becomes one paragraph per top-level bullet item, with wrapped
        # continuation lines attached to their bullet.
        if any(re.match(r"^\s*(?:[-*+]|\d+\.)\s+", line) for line in block):
            items: list[list[str]] = []
            for line in block:
                if re.match(r"^\s*(?:[-*+]|\d+\.)\s+", line):
                    items.append([line])
                elif items:
                    items[-1].append(line)
                else:
                    items.append([line])
            for item in items:
                text = clean_inline(" ".join(item))
                text = re.sub(r"^(?:[-*+]|\d+\.)\s+", "", text).strip()
                if text:
                    paragraphs.append(text)
        else:
            text = clean_inline(" ".join(line.strip() for line in block))
            if text:
                paragraphs.append(text)
        block = []

    for raw in lines:
        line = raw.rstrip()
        stripped = line.strip()

        fence_match = re.match(r"^\s*(```+|~~~+)", line)
        if fence_match:
            flush_block()
            marker = fence_match.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_char = marker
            elif marker == fence_char:
                in_fence = False
            continue
        if in_fence:
            continue

        if not stripped:
            flush_block()
            continue
        if stripped.startswith("#"):
            flush_block()
            continue
        if stripped.startswith("|"):
            flush_block()
            continue
        if re.fullmatch(r"(?:---+|___+|\*\*\*+)", stripped):
            flush_block()
            continue
        block.append(line)

    flush_block()
    return paragraphs


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--readme", type=Path, default=root / "README.md")
    parser.add_argument("--dry-run", action="store_true", help="list paragraphs without synthesizing audio")
    parser.add_argument("--limit", type=int, default=0, help="read only the first N paragraphs (0 = all)")
    args = parser.parse_args()

    text = args.readme.read_text(encoding="utf-8")
    paragraphs = extract_paragraphs(text)
    if args.limit > 0:
        paragraphs = paragraphs[: args.limit]
    total = len(paragraphs)
    print(f"README: {args.readme} — {total} paragraph(s)", flush=True)

    for index, paragraph in enumerate(paragraphs, 1):
        preview = paragraph[:90] + ("…" if len(paragraph) > 90 else "")
        print(f"[{index}/{total}] ({len(paragraph)} chars) {preview}", flush=True)
        if args.dry_run:
            continue
        # No -o: audio is ephemeral (built and played from RAM). subprocess.run waits until
        # playback completes, so consecutive paragraphs never overlap or cut each other off.
        result = subprocess.run(
            [
                "tts_speak",
                "--voice",
                "vocoder_scientist",
                "--language",
                "en_us",
                "--timeout",
                "300",
                "-",
            ],
            input=paragraph,
            text=True,
        )
        if result.returncode != 0:
            print(f"tts_speak failed for paragraph {index} (exit {result.returncode})", file=sys.stderr)
            return result.returncode
        time.sleep(0.25)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
