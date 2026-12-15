"""Pointing (core/pointing.py): Master shows her a frame of his screen or camera; she answers pointing at things."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core import pointing

AETHER = Path(__file__).resolve().parent.parent
PICTURE = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD="


def test_marks_become_points_and_leave_what_she_says():
    said, points = pointing.take_points(
        "The switch is here [POINT:820,640:power switch], and the fuse is below it [POINT:810,900:fuse].")
    assert said == "The switch is here, and the fuse is below it."
    assert [(p["x"], p["y"], p["label"]) for p in points] == [(0.82, 0.64, "power switch"), (0.81, 0.9, "fuse")]
    assert 0 < points[0]["share"] < points[1]["share"] <= 1


def test_a_point_off_the_picture_is_left_out():
    said, points = pointing.take_points("Up there [POINT:1500,200:sky] and here [POINT:100,200].")
    assert said == "Up there and here." and points == [{"x": 0.1, "y": 0.2, "label": "", "share": points[0]["share"]}]


def test_a_request_without_a_question_or_with_something_else_than_a_picture_is_refused():
    with pytest.raises(ValueError):
        pointing.ask("", PICTURE)
    with pytest.raises(ValueError):
        pointing.ask("What is this?", "https://example.com/a.jpg")
    with pytest.raises(ValueError):
        pointing.ask("What is this?", "data:text/html;base64,PGI+")


def test_without_a_point_route_she_says_she_cannot_look(monkeypatch):
    monkeypatch.setattr(pointing, "route_is_set", lambda: False)
    monkeypatch.setattr(pointing, "call_llm_gateway", lambda *a, **k: pytest.fail("no model may be asked"))
    res = pointing.ask("What is this?", PICTURE)
    assert res["ok"] is False and "can't look" in res["answer"] and res["points"] == []


def test_the_picture_goes_with_the_question_on_the_point_route(monkeypatch):
    sent = {}

    def gateway(messages, **kw):
        sent.update(messages=messages, **kw)
        return {"success": True, "model": "omniroute:gemini/gemini-3-flash-preview",
                "content": "That's the launcher [POINT:120,80:launcher]."}

    monkeypatch.setattr(pointing, "route_is_set", lambda: True)
    monkeypatch.setattr(pointing, "call_llm_gateway", gateway)
    res = pointing.ask("Where is the launcher?", PICTURE, history=[{"role": "user", "content": "Hi"},
                                                                     {"role": "assistant", "content": "Hello, Master."}])
    assert sent["role"] == "point"
    assert "never guess at text you cannot read" in sent["messages"][0]["content"]
    assert "Never lie to Master" in sent["messages"][0]["content"]
    assert sent["messages"][1:3] == [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello, Master."}]
    assert sent["messages"][-1]["content"] == [{"type": "text", "text": "Where is the launcher?"},
                                               {"type": "image_url", "image_url": {"url": PICTURE}}]
    assert res == {"ok": True, "answer": "That's the launcher.", "model": "omniroute:gemini/gemini-3-flash-preview",
                   "points": [{"x": 0.12, "y": 0.08, "label": "launcher", "share": res["points"][0]["share"]}]}


def test_no_model_that_can_see_answering_is_said_plainly(monkeypatch):
    monkeypatch.setattr(pointing, "route_is_set", lambda: True)
    monkeypatch.setattr(pointing, "call_llm_gateway", lambda *a, **k: {"success": False})
    res = pointing.ask("What is this?", PICTURE)
    assert res["ok"] is False and "None of the models that can see answered" in res["answer"]


def test_the_point_route_holds_only_models_measured_to_point():
    routes = json.loads((AETHER / "llm_routes.json").read_text(encoding="utf-8"))["routes"]
    assert routes["point"] and set(routes["point"]) <= {"omniroute:gemini/gemini-3-flash-preview",
                                                         "gemini:gemini-3-flash-preview"}
    assert routes["point"][-1] == "gemini:gemini-3-flash-preview"      # the paid key comes last


def test_the_look_endpoint(monkeypatch):
    from server import app
    monkeypatch.setattr(pointing, "ask", lambda q, image, history=None: {"ok": True, "answer": f"About: {q}",
                                                                         "points": [], "model": "m"})
    r = TestClient(app).post("/api/aether/look", json={"question": "What is this?", "image": PICTURE})
    assert r.status_code == 200 and r.json()["answer"] == "About: What is this?"

    def refuse(q, image, history=None):
        raise ValueError("no question")

    monkeypatch.setattr(pointing, "ask", refuse)
    r = TestClient(app).post("/api/aether/look", json={"question": "", "image": PICTURE})
    assert r.status_code == 400 and r.json()["detail"] == "no question"
