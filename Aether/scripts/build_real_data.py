"""
Downloads small public corpora once and writes the real-speech training data the addressing gate uses.

data/reply_pairs.json  real (previous line, next line, is_reply) pairs from the Cornell Movie-Dialogs corpus.
data/real_cold.json    people talking to each other (Cornell lines, DailyDialog turns: never for Aether) and assistant
                       requests (CLINC150 in-scope: for Aether), for the case where Aether has not just spoken.

A true pair is a line and its answer in the same scene (a person replying to what was just said); a false pair keeps the
line but swaps in a random reply from elsewhere. The addressing gate learns from these what "answering what was just
said" looks like, so a stranger's remark right after Aether spoke is not mistaken for a reply to it.

    Aether/venv/Scripts/python.exe scripts/build_real_data.py          # downloads ~25 MB once, writes ~1 MB
"""
import ast
import json
import random
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "spawn99/CornellMovieDialogCorpus"
DATA = Path(__file__).resolve().parent.parent / "data"
PAIRS_OUT = DATA / "reply_pairs.json"
COLD_OUT = DATA / "real_cold.json"
COLD_PER_SOURCE = 1000
PAIRS = 2000


def words(t: str) -> int:
    return len(t.split())


def main():
    lines = pd.read_parquet(hf_hub_download(REPO, "data/movie_lines-00000-of-00001.parquet", repo_type="dataset"))
    text = {r.lineID: re.sub(r"\s+", " ", str(r.utterance)).strip() for r in lines.itertuples()}
    convs = Path(hf_hub_download(REPO, "movie_conversations.txt", repo_type="dataset")).read_text(encoding="latin-1")
    adjacent = []
    for row in convs.splitlines():
        ids = ast.literal_eval(row.split(" +++$+++ ")[-1])
        adjacent += [(text.get(a, ""), text.get(b, "")) for a, b in zip(ids, ids[1:])]
    adjacent = [(a, b) for a, b in adjacent if 3 <= words(a) <= 40 and 2 <= words(b) <= 40]
    rng = random.Random(11)
    rng.shuffle(adjacent)
    chosen = adjacent[:PAIRS]
    replies = [b for _, b in adjacent[PAIRS:PAIRS * 3]]
    rows = [{"prev": a, "next": b, "reply": 1} for a, b in chosen]
    rows += [{"prev": a, "next": rng.choice(replies), "reply": 0} for a, _ in chosen]
    DATA.mkdir(parents=True, exist_ok=True)
    PAIRS_OUT.write_text(json.dumps(rows, ensure_ascii=False))
    print(f"wrote {len(rows)} pairs ({PAIRS} real replies, {PAIRS} swapped) to {PAIRS_OUT}")

    def pick(items):
        items = [i for i in dict.fromkeys(items) if 3 <= words(i) <= 40]
        rng.shuffle(items)
        return items[:COLD_PER_SOURCE]

    cold = [{"text": t, "label": "observe", "source": "movie"} for t in pick(list(text.values()))]
    daily = pd.read_parquet(hf_hub_download("OpenRL/daily_dialog", "data/train-00000-of-00001-f151c79abb2c1fd5.parquet", repo_type="dataset"))
    cold += [{"text": t, "label": "observe", "source": "daily"}
             for t in pick([re.sub(r"\s+", " ", t).strip() for d in daily.dialog for t in d])]
    clinc = pd.read_parquet(hf_hub_download("clinc/clinc_oos", "plus/train-00000-of-00001.parquet", repo_type="dataset"))
    clinc = clinc[clinc.intent != 42]                          # 42 is the out-of-scope class
    cold += [{"text": t, "label": "speak", "source": "commands"} for t in pick(list(clinc.text))]
    COLD_OUT.write_text(json.dumps(cold, ensure_ascii=False))
    print(f"wrote {len(cold)} cold rows to {COLD_OUT}")


if __name__ == "__main__":
    main()
