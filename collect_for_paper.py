import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper_inputs.txt"
TEXT_EXT = {".py", ".txt", ".csv", ".md", ".json", ".log", ".tsv"}
SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    ".ipynb_checkpoints",
    "site-packages",
}
lines_out = []


def say(s=""):
    lines_out.append(s)


def all_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts):
            yield p


def read(p, limit_bytes=400_000):
    try:
        if p.stat().st_size > limit_bytes:
            return None
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None


def rel(p):
    return str(p.relative_to(ROOT))


def grep(text, pattern, context=1, max_hits=60):
    rx = re.compile(pattern, re.IGNORECASE)
    rows = text.splitlines()
    hits, shown = 0, set()
    for i, row in enumerate(rows):
        if rx.search(row):
            for j in range(max(0, i - context), min(len(rows), i + context + 1)):
                if j not in shown:
                    say(f"  {j + 1:5d}: {rows[j]}")
                    shown.add(j)
            say("  ...")
            hits += 1
            if hits >= max_hits:
                say("  (more matches cut)")
                break


def dump(text, max_lines=200):
    rows = text.splitlines()
    for r in rows[:max_lines]:
        say("  " + r)
    if len(rows) > max_lines:
        say(f"  ... ({len(rows) - max_lines} more lines cut)")


files = [p for p in all_files() if p.suffix.lower() in TEXT_EXT]
name = lambda p: rel(p).lower()

say("=" * 70)
say("FOLDER CONTENTS")
say("=" * 70)
for p in sorted(all_files()):
    if len(p.relative_to(ROOT).parts) <= 4:
        say("  " + rel(p))

say("\n" + "=" * 70)
say("1. GRU-D SETTINGS")
say("=" * 70)
for p in files:
    if p.suffix == ".py" and (
        "exp18" in name(p) or "grud" in name(p) or "gru_d" in name(p)
    ):
        t = read(p)
        if t:
            say(f"\n--- {rel(p)}")
            grep(
                t,
                r"hidden|lr\b|learning_rate|batch|epoch|patience|pos_weight|class_weight|weight_decay|optim|dropout|early",
                context=0,
            )

say("\n" + "=" * 70)
say("2. RECALL AT FIXED FALSE-ALARM RATES")
say("=" * 70)
for p in files:
    if "exp15" in name(p) or "sv_point2" in name(p) or "sv_point3" in name(p):
        t = read(p)
        if t is None:
            continue
        say(f"\n--- {rel(p)}")
        if p.suffix == ".py":
            grep(
                t,
                r"hidden|visible|multi|n_modes|reveal|precision|fa_rate|false",
                context=1,
                max_hits=40,
            )
        else:
            dump(t)

say("\n" + "=" * 70)
say("3. METROPT-3 SET-UP")
say("=" * 70)
for p in files:
    if p.suffix == ".py" and (
        "exp16" in name(p) or "exp10" in name(p) or "metro" in name(p)
    ):
        t = read(p)
        if t:
            say(f"\n--- {rel(p)} (first 60 lines)")
            dump(t, max_lines=60)
            say(f"\n--- {rel(p)} (key lines)")
            grep(
                t,
                r"window|sensor|cols|columns|group|split|train|test|schedule|mask|resample|freq|event|F2|F3|F4|minute|hour",
                context=0,
                max_hits=80,
            )

say("\n" + "=" * 70)
say("4. HIDDEN / VISIBLE LABELS")
say("=" * 70)
for p in files:
    if p.suffix == ".py":
        t = read(p)
        if (
            t
            and re.search(r"hidden", t, re.IGNORECASE)
            and re.search(r"visible|reveal", t, re.IGNORECASE)
        ):
            say(f"\n--- {rel(p)}")
            grep(
                t,
                r"def .*hidden|hidden\s*=|visible\s*=|reveal|multi|n_modes|causal",
                context=2,
                max_hits=25,
            )

say("\n" + "=" * 70)
say("5. LEAK TEST")
say("=" * 70)
for p in files:
    if "leak" in name(p):
        t = read(p)
        if t:
            say(f"\n--- {rel(p)}")
            dump(t, max_lines=150)

say("\n" + "=" * 70)
say("6. SUMMARY RESULT TABLES")
say("=" * 70)
for p in files:
    if p.suffix.lower() in {".csv", ".txt", ".md"} and re.search(
        r"summary|session|results?_", name(p)
    ):
        t = read(p, limit_bytes=60_000)
        if t:
            say(f"\n--- {rel(p)}")
            dump(t, max_lines=80)

OUT.write_text("\n".join(lines_out), encoding="utf-8")
print(f"Done. Upload this file to Claude: {OUT}")
