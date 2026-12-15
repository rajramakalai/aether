"""
Writes static/js/openui/schema.json: the parts of OpenUI's chat library (@openuidev/react-ui, MIT) she may put on
Master's screen, read from OpenUI's published spec of that library (fetch.sh downloads it at the pinned release).

core/genui.py reads the result for her prompt menu and the server's checks; her page draws with the library itself
(openui-bundle.min.js), so a block that passes here is one the page knows how to draw.

Left out of her screen:
- pictures (Image, ImageBlock, ImageGallery, ListItem.image): the browser would load them from outside sites, and
  nothing but model calls leaves Master's machines; an address a model writes may also be made up;
- forms and buttons: their actions have nothing on her page to go to. Clicking a follow-up does work: it sends its
  words to her as Master's next message;
- reactive bindings and actions (Callout.visible, ListItem.action, and ListItem.actionLabel, which shows only with
  an action), which need OpenUI Lang features her server does not read;
- Tag.icon: the spec says text, but the browser bundle (a slightly later react-ui) takes an Icon part there, which
  the spec does not have. The bundle's extra trailing arguments (Card.variant, chart height, TagBlock.size,
  ListBlock.size) are simply not offered. Every other argument was compared with the bundle on 2026-12-08: same
  names, same order.

    python3 scripts/openui/make_schema.py <chat-system-prompt.spec.json> static/js/openui/schema.json
"""
import json
import sys

LEFT_OUT = {"Image", "ImageBlock", "ImageGallery", "Form", "FormControl", "Label", "Input", "TextArea", "Select",
            "SelectItem", "DatePicker", "Slider", "CheckBoxGroup", "CheckBoxItem", "RadioGroup", "RadioItem",
            "SwitchGroup", "SwitchItem", "Button", "Buttons"}
UNUSED_ARGS = {("ListItem", "image"), ("ListItem", "actionLabel"), ("ListItem", "action"), ("Callout", "visible"),
               ("Tag", "icon")}
# Notes in OpenUI's prompt that are about what she cannot use, or tell a model to make things up.
DROP_NOTE = ("image", "img1", "Form", "picsum")
# Notes that say more than her screen does: a ListItem is clickable only with an action, which she does not use.
NOTE_FIX = {"numbered, clickable lists": "numbered lists",
            "Clicking a ListItem or FollowUpItem sends its text to the LLM as a user message":
            "Clicking a FollowUpItem sends its text to you as Master's next words",
            "Set isFoldable=false": "Give false as SectionBlock's second argument"}


def _strip(s):
    """The schema without references to parts she does not use."""
    if isinstance(s, dict):
        if "anyOf" in s:
            s = dict(s, anyOf=[a for a in s["anyOf"] if a.get("$ref", "").rsplit("/", 1)[-1] not in LEFT_OUT])
        return {k: _strip(v) for k, v in s.items()}
    if isinstance(s, list):
        return [_strip(x) for x in s]
    return s


def main(spec_path: str, out_path: str) -> None:
    spec = json.load(open(spec_path, encoding="utf-8"))
    defs = {}
    for name, d in spec["schema"]["$defs"].items():
        if name in LEFT_OUT:
            continue
        d = _strip(d)
        for (comp, arg) in UNUSED_ARGS:
            if comp == name:
                d["properties"][arg] = {"not": {}}      # kept in place: arguments are positional
        defs[name] = d
    groups = []
    for g in spec["componentGroups"]:
        names = [n for n in g["components"] if n not in LEFT_OUT]
        if names:
            notes = [n for n in g.get("notes", []) if not any(w in n for w in DROP_NOTE)]
            for old, new in NOTE_FIX.items():
                notes = [n.replace(old, new) for n in notes]
            groups.append({"name": g["name"], "components": names, "notes": notes})
    out = {"source": "@openuidev/react-ui 0.20.0 chat library (MIT), docs/generated/chat-system-prompt.spec.json",
           "root": spec["root"], "groups": groups, "$defs": defs}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
