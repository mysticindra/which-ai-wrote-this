"""Fake Dolly-shaped rows for offline tests."""
import json, random, sys
rng = random.Random(0)
cats = ["open_qa","general_qa","brainstorming","creative_writing","closed_qa","summarization","classification"]
words = "the river city light ancient model garden stone music data winter market history engine story".split()
with open(sys.argv[1], "w") as f:
    for i in range(3000):
        c = rng.choice(cats)
        instr = f"Question {i}: tell me about " + " ".join(rng.choices(words, k=rng.randint(3,12)))
        resp = " ".join(rng.choices(words, k=rng.randint(10,200)))
        ctx = "some passage" if c in ("closed_qa","summarization") else ""
        if i % 97 == 0: instr = "Question 5: tell me about the river"  # duplicates
        f.write(json.dumps({"instruction": instr, "context": ctx, "response": resp, "category": c}) + "\n")
