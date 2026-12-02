# Copyright (c) 2026 Jeongyeon Hwang, Anshul Nasery, Sewoong Oh and Jungseul Ok
# Licensed under the Responsible AI SOURCE CODE License, Version 1.1
# (see LICENSE_CODE).

"""Export full French responses for manual comparison; this script does not call a model."""
import argparse
import html
import json
import random
from pathlib import Path

MODELS = [
    ("base", "Base"),
    ("scw_kgw_d4", "SCW"),
    ("neartie_q30_d4", "Near-Tie q=30"),
    ("neartie_q50_d4", "Near-Tie q=50"),
]


def _fence(text: str) -> str:
    longest = max((len(part) for part in text.split("\n") if part and set(part) == {"`"}), default=0)
    return "`" * max(3, longest + 1)


def _read_scores(path: Path, expected: int) -> dict[str, list[dict | None]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    result = {}
    for key, rows in data.items():
        if not isinstance(rows, list):
            continue
        # Current score_ppl output is aligned; older compact files are usable only when
        # they carry explicit prompt indices.
        if len(rows) == expected:
            result[key] = rows
        else:
            aligned = [None] * expected
            for row in rows:
                if isinstance(row, dict) and isinstance(row.get("prompt_index"), int):
                    index = row["prompt_index"]
                    if 0 <= index < expected:
                        aligned[index] = row
            result[key] = aligned
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()
    data_by_model = {}
    prompts = None
    for key, _ in MODELS:
        path = args.dir / f"comps_{key}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"missing or invalid completion file {path}: {exc}")
        if not isinstance(data.get("prompts"), list) or not isinstance(data.get("completions"), list):
            raise SystemExit(f"{path} must contain prompts and completions arrays")
        if len(data["prompts"]) != 500 or len(data["completions"]) != 500:
            raise SystemExit(f"{path} must contain exactly 500 prompts and completions")
        if prompts is None:
            prompts = data["prompts"]
        elif data["prompts"] != prompts:
            raise SystemExit(f"prompt order differs in {path}")
        data_by_model[key] = data["completions"]

    scores = _read_scores(args.dir / "ppl_raw.json", 500)
    random_ids = set(random.Random(args.seed).sample(range(500), 10))
    choices = []
    base_rows = scores.get("base", [])
    q30_rows, q50_rows = scores.get("neartie_q30_d4", []), scores.get("neartie_q50_d4", [])
    for index in range(500):
        if index in random_ids or index >= len(base_rows):
            continue
        base = base_rows[index]
        if not isinstance(base, dict) or not base.get("valid") or "ppl" not in base:
            continue
        diffs = []
        for label, rows in (("Near-Tie q=30", q30_rows), ("Near-Tie q=50", q50_rows)):
            if index < len(rows) and isinstance(rows[index], dict) and rows[index].get("valid"):
                diff = abs(rows[index]["ppl"] - base["ppl"])
                diffs.append((diff, label))
        if diffs:
            diff, label = max(diffs)
            choices.append((diff, index, label))
    choices.sort(key=lambda item: (-item[0], item[1]))
    selected_diff = choices[:10]
    if len(selected_diff) < 10:
        raise SystemExit("cannot choose 10 high-PPL-difference examples; score Base and both Near-Tie models first")
    groups = [("Random sample", index, None) for index in sorted(random_ids)]
    groups.extend((f"Largest Base vs. {near} PPL gap ({gap:.4f})", index, near)
                  for gap, index, near in selected_diff)

    def ppl_text(key: str, index: int) -> str:
        rows = scores.get(key, [])
        if index < len(rows) and isinstance(rows[index], dict) and rows[index].get("valid"):
            return f"{rows[index]['ppl']:.4f}"
        return "not scored"

    html_parts = ["<!doctype html><html lang='fr'><head><meta charset='utf-8'>",
                  "<meta name='viewport' content='width=device-width,initial-scale=1'>",
                  "<title>Exemples français — Base, SCW et Near-Tie</title><style>",
                  "body{font:16px/1.55 system-ui,sans-serif;max-width:1500px;margin:2rem auto;padding:0 1rem;color:#20242a}",
                  ".sample{border:1px solid #ccd2da;border-radius:12px;padding:1rem;margin:1.5rem 0}",
                  ".responses{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.8rem}",
                  ".response{border:1px solid #e1e5eb;border-radius:8px;padding:.8rem;min-width:0}",
                  ".response h3{margin:.1rem 0 .5rem;font-size:1rem}.text{white-space:pre-wrap;overflow-wrap:anywhere}",
                  "@media(max-width:900px){.responses{grid-template-columns:repeat(2,minmax(0,1fr))}}",
                  "@media(max-width:600px){body{margin:1rem auto}.responses{grid-template-columns:1fr}}</style></head><body>",
                  "<h1>Exemples de générations françaises</h1>",
                  f"<p>500 prompts de WritingPrompts-fr. Groupe aléatoire : seed {args.seed}. "
                  "Le groupe PPL contient les plus grands écarts absolus observés entre Base et l’un des deux Near-Tie. "
                  "Ces exemples ne sont pas des notes de qualité.</p>"]
    md_parts = ["# Exemples de générations françaises", "",
                f"500 prompts de WritingPrompts-fr. Groupe aléatoire : seed `{args.seed}`. "
                "Le groupe PPL contient les plus grands écarts absolus observés entre Base et l’un des deux Near-Tie. "
                "Ces exemples ne sont pas des notes de qualité.", ""]
    for number, (group, index, near_choice) in enumerate(groups, 1):
        prompt = prompts[index]
        html_parts.extend([f"<section class='sample'><h2>{number}. Prompt {index + 1} — {html.escape(group)}</h2>",
                           f"<p><strong>Prompt</strong><br><span class='text'>{html.escape(prompt)}</span></p>",
                           "<div class='responses'>"])
        md_parts.extend([f"## {number}. Prompt {index + 1} — {group}", "", "**Prompt**", "",
                         _fence(prompt), prompt, _fence(prompt), ""])
        for key, label in MODELS:
            completion = data_by_model[key][index]
            value = ppl_text(key, index)
            html_parts.append(f"<article class='response'><h3>{html.escape(label)} · PPL {value}</h3>"
                              f"<div class='text'>{html.escape(completion)}</div></article>")
            fence = _fence(completion)
            md_parts.extend([f"### {label} — PPL {value}", "", fence, completion, fence, ""])
        html_parts.append("</div></section>")
        md_parts.append("---\n")
    html_parts.append("</body></html>")
    (args.dir / "examples_french.html").write_text("\n".join(html_parts) + "\n", encoding="utf-8")
    (args.dir / "examples_french.md").write_text("\n".join(md_parts), encoding="utf-8")
    print(f"wrote 20 full examples to {args.dir / 'examples_french.html'} and examples_french.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
