---
title: Which AI wrote this?
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Which of 12 sources wrote a text? A research demo with limits.
---

# Which AI wrote this?

Paste an English text; the app scores how much it resembles 12 sources (a human, nine open models, Claude
Sonnet 5.5, Gemini Hydrogen) with an ensemble of a character/word n-gram linear model and a fine-tuned
`roberta-base`, and highlights the words that pushed the n-gram half toward its best guess.

It is a research demo: about 58% accuracy over 12 classes (chance 8%), much worse on short or unformatted text.
The limits are listed on the page itself. Code, data description and every measurement:
<https://github.com/mysticindra/which-ai-wrote-this>.

Files: `app.py` (UI), `detector.py` (ensemble + attribution), `artifacts/` (n-gram model, calibration, the
numbers quoted on the page). The roberta weights live in the model repo `redorigins2/which-ai-wrote-this-roberta`.
