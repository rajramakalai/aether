"""A finding is read again by the verifier before it goes into her memory; its verdict is what she keeps."""
from explorer.explorer import Explorer
from explorer.ledger import DONE, OPEN, PARKED
from test_explorer import KOKORO, NOW, ScriptedLLM, answer, way, world  # noqa: F401  (world is a fixture)

Q = "How does Kokoro stream audio?"


def explorer_with(world, first, second):
    cfg, emb, tree, led = world
    gid, _ = led.add(Q, emb.embed([Q])[0], 0.5, now=NOW)
    led.mark_seen([KOKORO], NOW)
    ex = Explorer(cfg, emb, tree, led, llm_json=ScriptedLLM(way("feeds"), first), sources=[lambda c: [KOKORO]],
                  clock=lambda: NOW, verify_json=second)
    return ex, gid


def test_a_claimed_finding_the_verifier_rejects_is_not_kept(world):
    cfg, emb, tree, led = world
    verifier = ScriptedLLM(answer(Q, finding="The text never says how it streams; nothing found is not proof.",
                                  answered=False))
    ex, gid = explorer_with(world, answer(Q, finding="Kokoro has no streaming at all."), verifier)
    r = ex.cycle(NOW)
    assert verifier.prompts and Q in verifier.prompts[0]                 # the same reading, read again
    assert r["outcome"] == "dead_end" and r["checked"] == "overruled"
    assert led.get(gid)["status"] == OPEN and "no streaming at all" not in str(tree.episodes())
    assert led.tries_of(gid)[0]["answered"] == 0


def test_a_confirmed_finding_is_kept_as_the_verifier_puts_it(world):
    cfg, emb, tree, led = world
    verifier = ScriptedLLM(answer(Q, finding="It streams 120 ms chunks.", lesson="Turn streaming on."))
    ex, gid = explorer_with(world, answer(Q, finding="It streams, roughly."), verifier)
    r = ex.cycle(NOW)
    assert r["outcome"] == "finding" and r["checked"] == "confirmed"
    g = led.get(gid)
    assert g["status"] == DONE and g["finding"] == "It streams 120 ms chunks." and g["question"] == Q


def test_without_a_verifier_answer_the_finding_is_kept_but_marked_unchecked(world):
    led = world[3]
    ex, gid = explorer_with(world, answer(Q, finding="It streams 120 ms chunks."), ScriptedLLM())   # gives nothing
    r = ex.cycle(NOW)
    assert r["outcome"] == "finding" and r["checked"] == "unchecked" and led.get(gid)["status"] == DONE
    assert led.last_cycle()["detail"] and '"checked": "unchecked"' in led.last_cycle()["detail"]


def test_an_unanswered_reading_is_not_sent_for_a_second_one(world):
    verifier = ScriptedLLM()
    ex, gid = explorer_with(world, answer(Q, finding="Nothing about it.", answered=False), verifier)
    r = ex.cycle(NOW)
    assert r["outcome"] == "dead_end" and verifier.prompts == [] and "checked" not in r


def test_without_a_verifier_set_up_findings_say_they_were_not_checked(world):
    cfg, emb, tree, led = world
    ex, gid = explorer_with(world, answer(Q, finding="It streams 120 ms chunks."), None)
    r = ex.cycle(NOW)
    assert r["outcome"] == "finding" and r["checked"] == "unchecked"
