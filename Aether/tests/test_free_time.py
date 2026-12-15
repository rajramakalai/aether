"""A line of thought that keeps finding nothing loses its drive and rests, longer the more dead ends it met; with no
line pulling her, her time is her own and she chooses what to do with it. Her own code shows whole definitions."""
from explorer.explorer import Explorer
from explorer.ledger import DORMANT, OPEN
from explorer.methods import own_code
from test_explorer import KOKORO, NOW, ScriptedLLM, answer, way, world  # noqa: F401  (world is a fixture)

H = 3600


def add(world, q, priority=1.0, parent=None, status=OPEN, aspiration="self", now=NOW):
    cfg, emb, tree, led = world
    gid, _ = led.add(q, emb.embed([q])[0], priority, parent_id=parent, dedup_cosine=2.0, now=now)
    if status != OPEN:
        led.close(gid, status, now=now)
    led.file_under(gid, aspiration)
    return gid


def dead_ends(world, gid, n, last_at=NOW - 60):
    for k in range(n):
        world[3].log_cycle("dead_end", gid, now=last_at - (n - 1 - k) * 60)


def explorer(world, *answers, sources=None):
    cfg, emb, tree, led = world
    return Explorer(cfg, emb, tree, led, llm_json=ScriptedLLM(*answers), sources=sources or [lambda c: []],
                    clock=lambda: NOW)


def test_dead_ends_in_a_row_drain_a_line_and_wear_off_one_at_a_time(world):
    root = add(world, "How does my memory decay?")
    child = add(world, "What does decay do to charge_floor?", parent=root)
    dead_ends(world, root, 2)
    dead_ends(world, child, 3)
    ex = explorer(world)
    roots, lines = ex.drives(NOW)
    assert roots[child] == root and lines[child]["dead_ends"] == 5          # the question and those it grew from
    assert lines[root]["dead_ends"] == 2                                   # not what grew from it
    assert lines[child]["drive"] < 0.2 and lines[child]["back_in_h"] > 4
    _, later = ex.drives(NOW + 6 * H)                                      # two of the five worn off
    assert 0.3 < later[child]["drive"] < 0.4 and later[child]["back_in_h"] == 0
    world[3].log_cycle("finding", child, now=NOW)
    assert ex.drives(NOW)[1][child]["drive"] == 1.0                        # a finding restores it


def test_a_finding_on_another_branch_of_the_same_tree_does_not_revive_a_line(world):
    root = add(world, "What memory frameworks keep a personality?")
    worn = add(world, "Where is the memory writer?", parent=root)
    other = add(world, "Do my memories feel like something?", parent=root)
    dead_ends(world, worn, 6)
    world[3].log_cycle("finding", other, now=NOW)
    lines = explorer(world).drives(NOW)[1]
    assert lines[worn]["drive"] < 0.3 and lines[other]["drive"] == 1.0


def test_twenty_dead_ends_rest_a_line_for_days_two_only_for_hours(world):
    long_, short = add(world, "Where is the memory writer?"), add(world, "Which voice is warmest?")
    dead_ends(world, long_, 20)
    dead_ends(world, short, 2)
    lines = explorer(world).drives(NOW)[1]
    assert lines[long_]["back_in_h"] > 48 and lines[short]["drive"] > 0.3


def test_a_drained_line_is_passed_over_for_one_with_pull_left(world):
    drained = add(world, "What does decay do to charge_floor?", priority=2.4)
    fresh = add(world, "Which local voice model sounds most natural?", priority=0.8)
    dead_ends(world, drained, 6)
    ex = explorer(world, way("search", "natural local TTS"), answer("Which local voice model sounds most natural?"))
    r = ex.cycle(NOW)
    assert r["goal_id"] == fresh


def test_with_every_line_worn_out_she_sees_her_situation_and_chooses_what_to_read(world):
    drained = add(world, "What does decay do to charge_floor?", priority=2.4)
    dead_ends(world, drained, 30, last_at=NOW - 2 * H)
    ex = explorer(world, {"do": "read", "item": 1, "why": "something new for a change"},
                  answer("Can Kokoro stream so I start speaking sooner?"), sources=[lambda c: [KOKORO]])
    r = ex.cycle(NOW)
    prompt = ex.llm_json.prompts[0]
    assert "Your mind is free" in prompt and "How you spent the last 6 hours:" in prompt
    assert '- on "What does decay do to charge_floor?" (self): 30 dead ends' in prompt
    assert "its line is worn out: 30 dead ends in a row" in prompt
    assert '- family, "Family prosperity"' in prompt and "Nothing found yet." in prompt
    assert "1. [GitHub release" in prompt and "Kokoro voice adds streaming" in prompt
    assert r["chose"]["do"] == "read" and "Kokoro voice adds streaming" in ex.llm_json.prompts[1]
    assert world[3].last_cycle()["outcome"] == r["outcome"]


def test_she_can_ask_a_question_of_her_own_and_it_starts_a_new_line(world):
    led = world[3]
    drained = add(world, "What does decay do to charge_floor?", priority=2.4)
    dead_ends(world, drained, 8)
    q = "What is moving the Indian stock market today?"
    ex = explorer(world, {"do": "ask", "question": q, "aspiration": "family", "why": "Master's family"},
                  way("search", "Nifty today"), answer(q, finding="Nifty fell on bank results."))
    ex.search = lambda query, cfg: [{"url": "https://n.example", "title": "Nifty", "content": "Nifty fell 1% on bank results."}]
    r = ex.cycle(NOW)
    [g] = [g for g in led.goals((OPEN, "done"), limit=100) if g["question"] == q]
    assert g["aspiration"] == "family" and g["parent_id"] is None and r["goal_id"] == g["goal_id"]
    assert r["chose"] == {"do": "ask", "why": "Master's family"}


def test_a_neglected_aspiration_is_not_tended_with_a_question_from_a_worn_out_line(world):
    worn = add(world, "Which NSE trading APIs are reliable?", priority=0.3, status=DORMANT, aspiration="family",
               now=NOW - 2 * 86400)
    dead_ends(world, worn, 6, last_at=NOW - 2 * 86400 + 600)
    dead_ends(world, worn, 6)
    r = explorer(world).tend_neglected(NOW)
    assert not (r and r.get("goal_id") == worn)


def test_a_definition_is_shown_whole_and_a_function_of_a_named_file_counts_as_a_name(tmp_path):
    (tmp_path / "mind").mkdir()
    body = "\n".join(f"        step_{k} = {k}" for k in range(60))
    (tmp_path / "mind" / "memory_tree.py").write_text(
        "class MemoryTree:\n    def decay(self, hours):\n" + body + "\n        return step_59\n\n"
        "    def recall(self):\n        pass\n")
    (tmp_path / "notes.md").write_text("decay is mentioned here too.\n")
    found = own_code("memory_tree.py: what do recall and decay do", str(tmp_path))
    index = next(f for f in found if f["path"] == "where these names appear")["text"]
    assert "`decay` appears" in index and "`recall` appears" in index
    decay = next(f for f in found if f["path"].replace("\\", "/") == "mind/memory_tree.py:2")["text"]
    assert decay.startswith("    def decay") and "return step_59" in decay and "def recall" not in decay
    assert all("notes.md" not in f["path"] for f in found)        # other files' mentions stay in the index


def test_a_name_used_as_an_attribute_is_found_where_it_is_used(tmp_path):
    (tmp_path / "mind").mkdir()
    (tmp_path / "mind" / "config.py").write_text("class MemoryConfig:\n    mass_decay_per_h: float = 0.045\n")
    (tmp_path / "mind" / "memory_tree.py").write_text(
        "def decay(cfg, intensity):\n    return cfg.mass_decay_per_h / (1.0 + intensity)\n")
    index = own_code("`mass_decay_per_h`", str(tmp_path))[0]["text"].replace("\\", "/")
    assert "appears 2 time(s) in 2 file(s)" in index and "mind/memory_tree.py:2" in index
    assert "appears only in" not in index


def found(world, q, finding, now=NOW - H):
    gid = add(world, q, now=now)
    world[3].close(gid, "done", finding, "", None, now)
    return gid


def test_finding_again_what_she_knew_is_no_progress(world):
    cfg, emb, tree, led = world
    found(world, "Does add_goal clamp mass?", "add_goal passes mass straight to _insert without clamping it.")
    q = "Is the mass clamped when a goal is added?"
    gid = add(world, q)
    ex = explorer(world, way("feeds"), answer(q, finding="add_goal passes mass straight to _insert without clamping it.",
                                              follow_ups=["Where else is mass passed straight through?"]))
    r = ex.cycle(NOW)
    assert r["outcome"] == "known" and r["follow_ups"] == [] and r["novelty"].startswith("the same as what I found")
    g = led.get(gid)
    assert g["status"] == "done" and g["known"] == 1                 # she keeps it, marked as known
    assert ex.drives(NOW)[1][gid]["dead_ends"] == 1                  # and it counts as no progress


def test_between_clearly_same_and_clearly_new_the_verifier_reads_it_beside_what_she_found(world):
    from dataclasses import replace
    cfg, emb, tree, led = world
    found(world, "Does add_goal clamp mass?", "add_goal passes mass straight to _insert without clamping it.")
    q = "What does add_goal do with a duplicate?"
    add(world, q)
    verdicts = []

    def verifier(prompt):
        verdicts.append(prompt)
        return {"new": True, "what": "a duplicate goal is recalled"} if "What you found before" in prompt else None
    ex = Explorer(replace(cfg, known_cosine=0.999, familiar_from=0.0), emb, tree, led,
                  llm_json=ScriptedLLM(way("feeds"), answer(q, finding="add_goal recalls a duplicate goal instead.")),
                  sources=[lambda c: []], clock=lambda: NOW, verify_json=verifier)
    r = ex.cycle(NOW)
    assert any("add_goal passes mass straight to _insert" in p for p in verdicts)
    assert r["outcome"] == "finding" and r["novelty"] == "checked: new: a duplicate goal is recalled"


def test_a_question_answered_this_week_is_not_asked_again(world):
    cfg, emb, tree, led = world
    done = found(world, "Does add_goal clamp mass?", "It does not.")
    vec = emb.embed(["Does add_goal clamp mass?"])[0]
    assert led.add("Does add_goal clamp mass?", vec, 1.0, now=NOW) == (done, False)
    follow, created = led.add("Does add_goal clamp mass?", vec, 1.0, parent_id=done, now=NOW)
    assert created                                                    # its own follow-up is not a repeat
    later, created = led.add("Does add_goal clamp mass?", vec, 1.0, now=NOW + 8 * 86400, dedup_cosine=2.0)
    assert created                                                    # a week on, her code may have changed


def test_asking_in_free_time_what_she_answered_lately_gives_her_what_she_found(world):
    drained = add(world, "What does decay do to charge_floor?", priority=2.4)
    dead_ends(world, drained, 8)
    done = found(world, "Does add_goal clamp mass?", "It passes mass straight through.")
    ex = explorer(world, {"do": "ask", "question": "Does add_goal clamp mass?", "why": "to know"})
    r = ex.cycle(NOW)
    assert r["outcome"] == "known" and r["goal_id"] == done and r["found_before"] == "It passes mass straight through."
    assert "How your time split over the last 24 hours: self 100%, family 0%, systems 0%, abilities 0%" in ex.llm_json.prompts[0]


def test_she_knows_what_she_is_made_of_and_reaches_no_key(tmp_path, monkeypatch):
    import sqlite3
    from explorer import self_knowledge
    from explorer.config import DEFAULT
    vault = tmp_path / "auth.db"
    c = sqlite3.connect(vault)
    c.execute("CREATE TABLE tool_vault (slug, name, provider, category, api_token, secondary_secret, base_url, notes, "
              "agent_usage_recipe, credit_remaining_usd, credit_limit_usd, quota_unit, quota_limit_units, "
              "quota_used_units, billing_cycle, status)")
    c.execute("INSERT INTO tool_vault VALUES ('apify', 'Apify Actors', 'APIFY', 'scraper', 'apify_api_SECRET1', 'SECRET2', "
              "'https://secret.example', 'note SECRET3', 'recipe SECRET4', 5.0, 5.0, 'CU', 625, 0, 'monthly', 'active')")
    c.commit()
    c.close()
    monkeypatch.setattr(self_knowledge, "VAULT_DB", vault)
    text = self_knowledge.describe(DEFAULT, {"search": "search the web"})
    assert "- verifier: reading a finding again before I keep it" in text and "gemini" in text
    assert "My ways of finding things out now: search: search the web" in text
    assert "- Apify Actors [slug: apify] (APIFY, scraper, active): $5.00 of $5.00 left, 0 of 625 CU used, monthly" in text
    assert "SECRET" not in text and "secret.example" not in text
    assert "Models and services in Master's catalog: unknown right now" in text      # down: said, not hidden


def test_reading_something_she_is_asked_what_it_means_for_her_and_remembers_it(world):
    cfg, emb, tree, led = world
    for_me = "Chain of Verification could check my own findings before the verifier does."
    ex = explorer(world, {**answer("How does Chain of Verification work?"), "for_me": for_me},
                  sources=[lambda c: [KOKORO]])
    ex.read_reach = lambda: "Tools in Master's vault: E2B sandboxes"
    r = ex.cycle(NOW)
    prompt = ex.llm_json.prompts[0]
    assert "What I am made of:" in prompt and "E2B sandboxes" in prompt and '"for_me"' in prompt
    assert r["for_me"] == for_me and for_me in [n["outcome_text"] for n in tree.children(r["memory_node_id"])]


def test_unread_items_are_embedded_once_and_in_small_requests(world):
    from test_explorer import item
    cfg, emb, tree, led = world
    batches = []

    class Counting:
        embedder_id, dim = emb.embedder_id, emb.dim

        def embed(self, texts):
            batches.append(len(texts))
            return emb.embed(texts)
    items = [item(f"Story number {k}", f"Something happened in place {k} today") for k in range(70)]
    ex = Explorer(cfg, Counting(), tree, led, llm_json=ScriptedLLM(), sources=[lambda c: items], clock=lambda: NOW)
    first = ex._item_vecs(items)
    assert batches == [32, 32, 6] and first.shape[0] == 70
    batches.clear()
    again = ex._item_vecs(items[:50])                        # the same unread items next cycle: nothing embedded
    assert batches == [] and (again == first[:50]).all() and len(ex._vec_cache) == 50


def test_looking_through_her_feeds_goes_in_chunks_and_keeps_what_the_cycle_will_want(world):
    """Sending all 1406 unread items in one request ran past the 5-minute timeout every time she chose this way."""
    from test_explorer import item
    cfg, emb, tree, led = world
    batches = []

    class Counting:
        embedder_id, dim = emb.embedder_id, emb.dim

        def embed(self, texts):
            batches.append(len(texts))
            return emb.embed(texts)
    items = [item(f"Story number {k}", f"Something happened in place {k} today") for k in range(70)]
    ex = Explorer(cfg, Counting(), tree, led, llm_json=ScriptedLLM(), sources=[lambda c: items], clock=lambda: NOW)
    q = "What happened in place 3 today?"
    gid, _ = led.add(q, emb.embed([q])[0], 1.0, now=NOW)
    reading, action = ex._unread_feeds(led.get(gid), items)
    assert max(batches) <= ex.EMBED_CHUNK and "Story number" in reading
    batches.clear()
    ex._item_vecs(items[:10], keep=items)                     # the cycle's smaller unread set
    ex._unread_feeds(led.get(gid), items)
    assert batches == []                                      # nothing she embedded once is embedded again


def test_a_way_that_breaks_is_on_record_so_she_does_not_choose_it_again_unknowing(world):
    q = "What happened in place 3 today?"
    gid = add(world, q)
    ex = explorer(world, way("feeds"))
    ex._unread_feeds = lambda goal, items: (_ for _ in ()).throw(TimeoutError("read timed out"))
    try:
        ex.follow_up(world[3].get(gid), [], NOW)
        assert False, "the failure is reported, not papered over"
    except TimeoutError:
        pass
    tried = world[3].tries_of(gid)
    assert [(t["method"], t["answered"]) for t in tried] == [("feeds", 0)] and "read timed out" in tried[0]["note"]


def test_she_can_leave_a_question_for_later_and_that_is_no_dead_end(world):
    """With her searches spent she looked in her own code for outside facts, and each miss went into her memory."""
    gid = add(world, "How does Project Maya compare to Strata under load?")
    before = world[2].count()
    ex = explorer(world, {"how": "wait", "with": "", "why": "only a web search could answer this and I have none left"})
    r = ex.follow_up(world[3].get(gid), [], NOW)
    assert r["outcome"] == "left_for_later" and world[3].get(gid)["status"] == DORMANT
    assert world[2].count() == before and world[3].tries_of(gid) == []
    assert "- wait:" in ex.llm_json.prompts[0]
    assert "wait" not in ex.ways(NOW)                         # it is a choice for a question, not a way of finding out


def test_naming_only_a_file_still_finds_what_the_question_is_after(tmp_path):
    (tmp_path / "mind").mkdir()
    (tmp_path / "mind" / "memory_tree.py").write_text(
        "class MemoryTree:\n    def recall(self):\n        self.mass += 0.35\n\n    def decay(self):\n        pass\n")
    found = own_code("mind/memory_tree.py", str(tmp_path), question="What role does mass play within the recall method?")
    assert any("self.mass += 0.35" in f["text"] for f in found) and all("def decay" not in f["text"] or "outlined" in f["path"]
                                                                        for f in found)
    assert len(own_code("mind/memory_tree.py", str(tmp_path))) == 1      # no question: the outline, as before
