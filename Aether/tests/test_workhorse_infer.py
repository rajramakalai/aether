"""Her answers to her workhorse: labelled inference from what her memories point to (2026-12-11)."""
import numpy as np

from explorer.workhorse_talk import WorkhorseTalk

NOW = 1_800_000_000.0


class _Emb:
    """Two-word embedder: 'kovil' and 'brief' axes, so the test controls which memory each query finds."""
    embedder_id = "test:2d"

    def embed(self, texts):
        out = []
        for t in texts:
            t = t.lower()
            v = np.array([t.count("locality") + t.count("kovil"), t.count("brief") + t.count("test")], dtype=np.float32)
            n = np.linalg.norm(v)
            out.append(v / n if n else np.array([0.0, 1.0], dtype=np.float32))
        return np.vstack(out)


class _Tree:
    def __init__(self, nodes):
        self.embedder = _Emb()
        self.nodes = nodes
        self.ids = [n["node_id"] for n in nodes]
        self.mat = self.embedder.embed([n["text"] for n in nodes])

    def similarities(self, vec):
        return self.ids, self.mat @ vec

    def get(self, node_id):
        return next(n for n in self.nodes if n["node_id"] == node_id)


class _Society:
    def __init__(self, task):
        self.task, self.messages = task, []

    def active(self):
        return [self.task]

    def get(self, tid):
        return self.task

    def post_message(self, tid, kind, text, reply_to=None):
        self.messages.append({"kind": kind, "text": text, "reply_to": reply_to})

    def hold(self, tid):
        raise AssertionError("not busy")


def _world():
    brief_nodes = [{"node_id": f"b{i}", "text": f"brief test brief test note {i}", "created_at": NOW} for i in range(6)]
    kov = {"node_id": "k1", "text": "Master asked for veg deals around kovil kovil springfield", "created_at": NOW}
    task = {"task_id": "wh-t1", "kind": "find_out", "status": "WAITING_ON_AETHER",
            "brief": "brief test brief test brief test " * 20,
            "waiting_question": {"id": 7, "text": "Which locality does Master live in?", "at": NOW},
            "messages": []}
    return _Tree(brief_nodes + [kov]), _Society(task)


def test_question_alone_recall_finds_memory_the_brief_would_push_out():
    tree, soc = _world()
    talk = WorkhorseTalk(soc, tree, None, llm_text=lambda p: "x", clock=lambda: NOW)
    only_ctx = talk._related_memories("Which locality does Master live in? " + soc.task["brief"][:300], NOW)
    both = talk._related_memories(["Which locality does Master live in?",
                                   "Which locality does Master live in? " + soc.task["brief"][:300]], NOW)
    assert "springfield" not in only_ctx          # the old single query loses it among brief-like memories
    assert "springfield" in both
    assert len(both.splitlines()) <= 8
    assert len(set(both.splitlines())) == len(both.splitlines())


def test_prompt_allows_labelled_inference_and_reserves_ask_master():
    tree, soc = _world()
    prompts = []
    talk = WorkhorseTalk(soc, tree, None, llm_text=lambda p: prompts.append(p) or
                         "Most likely Springfield, judging by the deals he asks for; he hasn't told me directly.",
                         clock=lambda: NOW)
    answered = talk.poll_once()
    assert len(answered) == 1 and "springfield" in prompts[0].lower()
    assert "give it as an inference" in prompts[0]
    assert "nothing in your memories points to the answer" in prompts[0]
    assert soc.messages[0]["text"].startswith("Most likely Springfield")


class _Ledger:
    def __init__(self, goals):
        self.goals = {g["goal_id"]: g for g in goals}

    def goal_by_task(self, tid):
        return next((g for g in self.goals.values() if g.get("task_id") == tid), None)

    def get(self, gid):
        return self.goals.get(gid)

    def proposals(self, statuses):
        return []


def test_origin_says_feed_or_master():
    feed = _Ledger([{"goal_id": "r", "parent_id": None, "why": "x", "source": "Some News Item"},
                    {"goal_id": "c", "parent_id": "r", "why": "raised while thinking over: y", "source": None,
                     "task_id": "wh-t1"}])
    master = _Ledger([{"goal_id": "r", "parent_id": None, "why": "Master asked me to hand this to a helper",
                       "source": None},
                      {"goal_id": "c", "parent_id": "r", "why": "z", "source": None, "task_id": "wh-t1"}])
    tree, soc = _world()
    o1 = WorkhorseTalk(soc, tree, feed)._origin_for_task("wh-t1")
    o2 = WorkhorseTalk(soc, tree, master)._origin_for_task("wh-t1")
    assert o1.startswith("Not Master") and "Some News Item" in o1
    assert o2 == "Master asked for this."
    assert WorkhorseTalk(soc, tree, _Ledger([]))._origin_for_task("wh-t1") == ""


def test_rules_keep_her_brief_questions_hers_and_one_master_note_per_task():
    class _Notes:
        def __init__(self):
            self.added = []

        def add(self, kind, words, by=None, why=None):
            self.added.append((kind, words))

    tree, soc = _world()
    notes, prompts = _Notes(), []
    reply = "I don't know. Assume the free tier and say so. [[ask_master: Which plan are you on, for the cost check?]]"
    talk = WorkhorseTalk(soc, tree, None, llm_text=lambda p: prompts.append(p) or reply, notes=notes,
                         clock=lambda: NOW)
    talk.poll_once()
    soc.task["waiting_question"] = {"id": 8, "text": "And the region?", "at": NOW}
    talk.poll_once()
    assert len(soc.messages) == 2 and len(notes.added) == 1
    assert "never pass them on to Master" in prompts[0]
    assert "Never tell it to ask Master" in prompts[0]


def test_prompt_lists_her_installed_tools_once_each_newest_first():
    class _L(_Ledger):
        def proposals(self, statuses):
            assert statuses == ("installed",)
            return [{"name": "veg_deals", "need": "old need"}, {"name": "weather", "need": "w"},
                    {"name": "veg_deals", "need": "nearby veg biryani deals"}]
    tree, soc = _world()
    prompts = []
    WorkhorseTalk(soc, tree, _L([]), llm_text=lambda p: prompts.append(p) or "ok", clock=lambda: NOW).poll_once()
    block = prompts[0].split("Tools you have built so far, newest first:\n", 1)[1].split("\n\n", 1)[0]
    assert block.splitlines() == ["- veg_deals: nearby veg biryani deals", "- weather: w"]
