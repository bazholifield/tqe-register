---
title: TQE Register
colorFrom: indigo
colorTo: yellow
sdk: gradio
sdk_version: 6.31.0
python_version: "3.10"
app_file: app.py
pinned: false
license: cc-by-4.0
short_description: Do quality-estimation models notice unnatural English?
---

# Do quality-estimation models notice unnatural English?

Each item is a Spanish sentence with two English translations that mean the same thing. One is what
a fluent speaker would say; the other is accurate but unnatural, the way Spanish interference or
literal machine translation makes it. Judge which is natural, then see how CometKiwi, an
XLM-RoBERTa quality-estimation baseline and a length baseline ranked the same pair, and how each
does on that category across the test set.

The 158 items are the hand-built test set from
[TQE Register](https://github.com/bazholifield/tqe-register), where the method and full results are.
Spanish sentences come from [Tatoeba](https://tatoeba.org) (CC BY 2.0 FR); the English versions and
annotations are mine. The scores shown are stored from the project's final run, so no model runs here.
