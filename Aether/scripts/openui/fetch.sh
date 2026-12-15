#!/usr/bin/env bash
# Fetches OpenUI's browser bundle (@openuidev/browser-bundle 0.2.4: react-lang, react-ui 0.20.0 and React in one
# script, MIT) and the published spec of its chat library, checks both against the hashes they were vetted at, and
# writes static/js/openui/{openui-bundle.min.js, openui-styles.css, LICENSE-openui.txt, schema.json}.
#
#   bash scripts/openui/fetch.sh [/tmp/openui-fetch]
#
# Her page serves these files itself: the bundle makes no network requests of its own (checked 2026-12-08), and
# nothing she draws loads anything from outside (pictures are left out, see make_schema.py).
# npm pack only downloads the tarball; no install scripts run.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../../static/js/openui"
WORK="${1:-/tmp/openui-fetch}"
mkdir -p "$WORK" "$OUT"
cd "$WORK"

check() { echo "$2  $1" | sha256sum -c - >/dev/null || { echo "unexpected $1"; exit 1; }; }
npm pack --silent @openuidev/browser-bundle@0.2.4 >/dev/null
tar -xzf openuidev-browser-bundle-0.2.4.tgz
check package/dist/openui-bundle.min.js dc8e5b21473ed0666df7b94b0f6e8d3e227c57a3b48eaf356af610771bc626d2
check package/dist/openui-styles.css cf8b366371332394ca5975748eba94cf7b8281565aba2e62ba27106055aeeb1c
curl -fsSL -o spec.json \
  "https://raw.githubusercontent.com/thesysdev/openui/%40openuidev/react-ui%400.20.0/docs/generated/chat-system-prompt.spec.json"
check spec.json 34c125678869bc6018bc3c8b509c02ffa14234fd332eec969a70317a78af5472

cp package/dist/openui-bundle.min.js package/dist/openui-styles.css "$OUT/"
cp package/LICENSE "$OUT/LICENSE-openui.txt"
python3 "$HERE/make_schema.py" spec.json "$OUT/schema.json"
sha256sum "$OUT/openui-bundle.min.js" "$OUT/openui-styles.css" "$OUT/schema.json"
