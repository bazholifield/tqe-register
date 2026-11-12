"""TQE Register: the test set item by item, with each scorer's judgment.

A visitor sees a Spanish sentence and two English translations that mean the same thing, judges
which one a fluent speaker would say, and then sees how CometKiwi, the EN-DE baseline and the
length baseline ranked that pair and how each does on its category overall. Every model judgment
is stored in triples.json (space/make_data.py), so the demo needs no model and runs on a free CPU
Space.

Visitors' judgments are recorded only when the Space has a LOG_REPO variable (a private dataset)
and an HF_TOKEN secret that can write to it; space/crowd.py summarises what they collect.
"""

import json
import os
import random
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr

TRIPLES = json.loads((Path(__file__).parent / "triples.json").read_text(encoding="utf-8"))
NAMES = {"calque": "calque", "literal": "literal translation", "register": "register",
         "article": "article", "word_order": "word order", "preposition": "preposition",
         "tense_aspect": "tense and aspect", "subject": "dropped subject",
         "false_friend": "false friend (control: the meaning changes)"}
SCORERS = [("cometkiwi", "CometKiwi"), ("ende", "EN-DE baseline"), ("shorter", "Prefer the shorter English")]
ALL = "All categories"
LEVELS = ["Native speaker", "Fluent", "Learning English"]
REPO = "https://github.com/bazholifield/tqe-register"

# Each scorer's accuracy per category, for the "this category" column.
_by_cat = defaultdict(list)
for _t in TRIPLES:
    _by_cat[_t["category"]].append(_t)
CATEGORY_ACC = {c: {k: sum(t[k] for t in ts) / len(ts) for k, _ in SCORERS} for c, ts in _by_cat.items()}

# Optional recording of visitors' judgments: appended to a JSONL file that CommitScheduler pushes
# to the dataset repo every ten minutes. One file per running copy of the app, so restarts never
# overwrite earlier judgments.
LOG = None
if os.environ.get("LOG_REPO") and os.environ.get("HF_TOKEN"):
    from huggingface_hub import CommitScheduler

    _log_dir = Path("judgments")
    _log_dir.mkdir(exist_ok=True)
    LOG = _log_dir / f"judgments-{uuid.uuid4().hex}.jsonl"
    SCHEDULER = CommitScheduler(repo_id=os.environ["LOG_REPO"], repo_type="dataset", folder_path=_log_dir,
                                path_in_repo="judgments", every=10, private=True)


def _record(s: dict, t: dict, chose_natural: bool, level: str | None):
    if LOG is None:
        return
    row = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "session": s["session"],
           "item": t["id"], "category": t["category"], "chose_natural": chose_natural,
           "natural_first": not s["flip"], "english": level, "ms": int((time.time() - s["shown"]) * 1000)}
    with SCHEDULER.lock, LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _deck(category: str) -> list[int]:
    idx = [i for i, t in enumerate(TRIPLES) if category == ALL or NAMES[t["category"]] == category]
    random.shuffle(idx)
    return idx


def _fresh(category: str = ALL) -> dict:
    return {"category": category, "deck": _deck(category), "pos": 0, "flip": random.random() < 0.5,
            "answered": False, "you": 0, "kiwi": 0, "seen": 0, "session": uuid.uuid4().hex, "shown": time.time()}


def _show(s: dict):
    t = TRIPLES[s["deck"][s["pos"] % len(s["deck"])]]
    a, b = (t["unnatural"], t["natural"]) if s["flip"] else (t["natural"], t["unnatural"])
    s["shown"] = time.time()
    return s, f"### {t['es']}", gr.Button(value=a, interactive=True), gr.Button(value=b, interactive=True), ""


def start(category: str):
    return _show(_fresh(category))


def judged(score: float) -> str:
    return "ranked the natural version higher" if score == 1 else (
        "scored them the same" if score == 0.5 else "ranked the unnatural version higher")


def pick(choice: int, s: dict, level: str | None):
    if s["answered"]:
        return s, gr.update(), gr.update(), gr.update()
    t = TRIPLES[s["deck"][s["pos"] % len(s["deck"])]]
    right = (choice == 1) == s["flip"]  # the natural version is B when flipped, else A
    _record(s, t, right, level)
    s.update(answered=True, seen=s["seen"] + 1, you=s["you"] + right, kiwi=s["kiwi"] + (t["cometkiwi"] == 1))
    verdict = ("**Your judgment matches the annotation.**" if right
               else f"**The annotation marks the other version as natural:** *{t['natural']}*")
    kind = "grammatical but unnatural" if t["severity"] == "unnatural" else "ungrammatical interference"
    n = len(_by_cat[t["category"]])
    rows = "\n".join(f"| {name} | {judged(t[key])} | {CATEGORY_ACC[t['category']][key]:.0%} |" for key, name in SCORERS)
    reveal = (
        f"{verdict}\n\n"
        f"**Category:** {NAMES[t['category']]}, {kind}. **What makes it unnatural:** {t['reason']}.\n\n"
        f"| Scorer | On this item | Correct on all {n} {NAMES[t['category']]} items |\n|---|---|---|\n{rows}\n\n"
        f"Items judged so far: {s['seen']}. You agreed with the annotation on {s['you']}, "
        f"CometKiwi on {s['kiwi']}."
    )
    return s, gr.Button(interactive=False), gr.Button(interactive=False), reveal


def next_item(s: dict):
    s.update(pos=s["pos"] + 1, flip=random.random() < 0.5, answered=False)
    return _show(s)


with gr.Blocks(title="TQE Register") as demo:
    gr.Markdown(
        "# Do quality-estimation models notice unnatural English?\n"
        "Each item is a Spanish sentence with two English translations that mean the same thing: one is "
        "what a fluent speaker would say, the other is accurate but shaped by Spanish. Judge which is "
        "natural, then see how three scorers ranked the pair and how each does on that category. "
        f"The items are the hand-built test set from [TQE Register]({REPO})."
    )
    state = gr.State(_fresh())
    with gr.Row():
        category = gr.Dropdown([ALL, *sorted(set(NAMES.values()))], value=ALL, label="Category")
        level = gr.Radio(LEVELS, label="Your English (optional)", visible=LOG is not None)
    spanish = gr.Markdown()
    with gr.Row():
        a = gr.Button()
        b = gr.Button()
    reveal = gr.Markdown()
    nxt = gr.Button("Next item", variant="primary")
    if LOG is not None:
        gr.Markdown("Your judgments are recorded anonymously (no account, no IP address) to compare how "
                    "people and models judge naturalness.")

    with gr.Accordion("Results on all 158 items", open=False):
        gr.Markdown(
            "| | Prefer shorter | EN-DE baseline | CometKiwi |\n|---|---|---|---|\n"
            "| Naturalness, all 150 items | 62% | 63% | **87%** |\n"
            "| Where length can't help (69) | 18% | 64% | **86%** |\n"
            "| Register (23) | 72% | 57% | **57%** |\n\n"
            "CometKiwi catches most interference but is close to chance on register: English that is "
            "too formal or too direct. Spanish sentences from [Tatoeba](https://tatoeba.org) (CC BY 2.0 FR). "
            f"Method and full results: [the repo]({REPO})."
        )

    outputs = [state, spanish, a, b, reveal]
    demo.load(start, category, outputs)
    category.change(start, category, outputs)
    a.click(lambda s, lv: pick(0, s, lv), [state, level], [state, a, b, reveal])
    b.click(lambda s, lv: pick(1, s, lv), [state, level], [state, a, b, reveal])
    nxt.click(next_item, state, outputs)

if __name__ == "__main__":
    demo.launch()
