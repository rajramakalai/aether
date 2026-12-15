// Draws the block she may put on Master's screen beside a reply (core/genui.py checked it on the server).
// The block is OpenUI Lang, drawn by OpenUI's own chat components: openui-bundle.min.js is
// @openuidev/browser-bundle 0.2.4 (react-lang, react-ui and React, MIT, fetched by scripts/openui/fetch.sh), served
// from her own page and loaded once, the first time she draws. React draws text as text: nothing she writes is read
// as HTML.
const BASE = new URL(".", import.meta.url).href;
let bundleReady = null;

function bundle() {
  if (!bundleReady) {
    bundleReady = new Promise((resolve, reject) => {
      if (window.__OpenUI) return resolve(window.__OpenUI);
      const css = document.createElement("link");
      css.rel = "stylesheet";
      css.href = BASE + "openui-styles.css?v=0.2.4";
      document.head.appendChild(css);
      const js = document.createElement("script");
      js.src = BASE + "openui-bundle.min.js?v=0.2.4";
      js.onload = () => (window.__OpenUI ? resolve(window.__OpenUI) : reject(new Error("the bundle did not start")));
      js.onerror = () => reject(new Error("the bundle did not load"));
      document.head.appendChild(js);
    });
    bundleReady.catch(() => { bundleReady = null; });
  }
  return bundleReady;
}

// Her page is dark; OpenUI's own dark theme, on the card surface OpenUI's chat puts a reply on.
const STYLE = `
.genui-block { margin-top: 10px; padding: 16px 18px; max-width: 760px; border-radius: var(--openui-radius-3xl, 16px);
  background: var(--openui-foreground, #1a1b1e); border: 1px solid var(--openui-border-default, rgba(255,255,255,.08)); }
.genui-left-out { margin-top: 10px; font-size: .8em; opacity: .65; font-style: italic; }
`;

function addStyle() {
  document.documentElement.setAttribute("data-openui-theme", "dark");
  if (document.getElementById("genui-style")) return;
  const s = document.createElement("style");
  s.id = "genui-style";
  s.textContent = STYLE;
  document.head.appendChild(s);
}

function line(cls, text) {
  const n = document.createElement("div");
  n.className = cls;
  n.textContent = text;
  return n;
}

/** Draws a checked block under `after`, with `missing` (parts the server left out, and why) as a line in it.
 *  A follow-up he clicks goes to onFollowUp(text), as his next words to her.
 *  Returns "" when drawn, or why it could not be. */
export async function drawBlock(text, after, missing, onFollowUp) {
  addStyle();
  let ui;
  try {
    ui = await bundle();
  } catch (e) {
    return `her page could not load OpenUI (${e.message || e})`;
  }
  const node = document.createElement("div");
  node.className = "genui-block";
  const mount = document.createElement("div");
  node.appendChild(mount);
  if (missing) node.appendChild(line("genui-left-out", `Left out: ${missing}`));
  after.insertAdjacentElement("afterend", node);
  const onAction = (e) => {
    if (e?.type === "continue_conversation" && e.humanFriendlyMessage && onFollowUp) {
      onFollowUp(e.humanFriendlyMessage);
    } else if (e?.type === "open_url") {
      const url = String(e.params?.url || "");
      if (/^https?:\/\//i.test(url)) window.open(url, "_blank", "noopener");
    }
  };
  const onError = (errs) => { if (errs?.length) console.warn("[genui]", errs.map((x) => x.message || x).join("; ")); };
  ui.createRoot(mount).render(ui.React.createElement(ui.Renderer,
    { response: text, library: ui.openuiChatLibrary, onAction, onError }));
  return "";
}

/** A line under her reply saying a block she wrote was left out, and why. */
export function leftOut(why, after) {
  addStyle();
  after.insertAdjacentElement("afterend", line("genui-left-out", `A drawing she wrote was left out: ${why}`));
}
