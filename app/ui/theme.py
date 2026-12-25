"""Visual theme and static HTML blocks (Apple-inspired, calm light UI)."""

from __future__ import annotations

CSS = """
:root {
  --bg: #f5f5f7;
  --surface: #ffffff;
  --ink: #1d1d1f;
  --muted: #6e6e73;
  --subtle: #86868b;
  --accent: #0071e3;
  --accent-hover: #0077ed;
  --border: rgba(0, 0, 0, 0.07);
}
html, body, .stApp {
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
    "Helvetica Neue", "Segoe UI", Roboto, sans-serif;
  color: var(--ink);
}
.stApp {
  background:
    radial-gradient(1100px 520px at 50% -8%, rgba(41, 151, 255, 0.13), transparent 62%),
    radial-gradient(900px 500px at 92% 8%, rgba(118, 92, 255, 0.09), transparent 60%),
    var(--bg);
}
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer,
[data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {
  display: none !important;
}
.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 1180px;
  margin: 0 auto;
  padding-top: 1.3rem;
  padding-bottom: 4rem;
}
h1, h2, h3, h4 { font-family: inherit; color: var(--ink); letter-spacing: -0.02em; }
a { color: var(--accent); }

/* Brand + navigation */
.brand { display: flex; align-items: center; gap: 0.6rem; font-weight: 700; font-size: 1.12rem; letter-spacing: -0.025em; }
.brand svg { display: block; }
.stButton button {
  border-radius: 980px;
  border: 1px solid rgba(0, 0, 0, 0.1);
  background: rgba(255, 255, 255, 0.9);
  color: var(--ink);
  font-weight: 600;
  padding: 0.5rem 1.05rem;
  min-height: 2.45rem;
  transition: transform 0.15s ease, box-shadow 0.2s ease, background 0.2s ease, border-color 0.2s ease;
}
.stButton button:hover {
  border-color: rgba(0, 0, 0, 0.18);
  background: #ffffff;
  box-shadow: 0 6px 16px rgba(0, 0, 0, 0.07);
  color: var(--ink);
}
.stButton button:active { transform: scale(0.98); }
button[data-testid="stBaseButton-primary"], .stButton button[kind="primary"] {
  background: var(--accent) !important;
  border-color: var(--accent) !important;
  color: #ffffff !important;
  box-shadow: 0 8px 20px rgba(0, 113, 227, 0.25);
}
button[data-testid="stBaseButton-primary"]:hover, .stButton button[kind="primary"]:hover {
  background: var(--accent-hover) !important;
  border-color: var(--accent-hover) !important;
  color: #ffffff !important;
  box-shadow: 0 10px 24px rgba(0, 113, 227, 0.32);
}
button[data-testid="stBaseButton-primary"]:focus:not(:active) { color: #ffffff; }

/* Hero */
.hero { text-align: center; padding: 3.1rem 0 0.4rem; }
.hero .eyebrow {
  display: inline-block;
  font-size: 0.76rem; font-weight: 650; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--accent); background: rgba(0, 113, 227, 0.08);
  border: 1px solid rgba(0, 113, 227, 0.14);
  padding: 0.4rem 0.9rem; border-radius: 999px; margin-bottom: 1.3rem;
}
.hero h1 {
  font-size: clamp(2.7rem, 6.2vw, 4.7rem);
  line-height: 1.04; letter-spacing: -0.045em; font-weight: 700;
  margin: 0 auto 1.15rem; max-width: 980px;
}
.hero h1 .grad {
  background: linear-gradient(90deg, #2997ff 0%, #5856d6 50%, #af52de 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero p.sub {
  font-size: clamp(1.05rem, 1.8vw, 1.28rem); line-height: 1.5;
  color: var(--muted); max-width: 740px; margin: 0 auto; font-weight: 400;
}

/* Provider strip */
.provider-block { text-align: center; margin-top: 3rem; }
.provider-block .caption { color: var(--subtle); font-size: 0.85rem; margin-bottom: 0.85rem; }
.provider-pills { display: flex; flex-wrap: wrap; gap: 0.55rem; justify-content: center; }
.provider-pill {
  background: rgba(255, 255, 255, 0.75); border: 1px solid var(--border);
  padding: 0.45rem 0.85rem; border-radius: 999px; font-size: 0.85rem;
  font-weight: 550; color: #3a3a3c; box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
}

/* Feature cards */
.feature-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 1.1rem; margin-top: 3rem;
}
.feature-card {
  background: rgba(255, 255, 255, 0.82);
  -webkit-backdrop-filter: blur(18px); backdrop-filter: blur(18px);
  border: 1px solid rgba(0, 0, 0, 0.06); border-radius: 24px;
  padding: 1.6rem; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.04);
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.feature-card:hover { transform: translateY(-3px); box-shadow: 0 16px 40px rgba(0, 0, 0, 0.07); }
.feature-icon {
  width: 2.6rem; height: 2.6rem; border-radius: 14px;
  background: linear-gradient(135deg, #e8f1ff, #f3edff); color: var(--accent);
  display: flex; align-items: center; justify-content: center; margin-bottom: 1rem;
}
.feature-card h3 { font-size: 1.08rem; font-weight: 650; margin: 0 0 0.45rem; }
.feature-card p { color: var(--muted); font-size: 0.95rem; line-height: 1.55; margin: 0; }

/* Flow panel */
.flow-panel {
  margin-top: 3rem; background: rgba(255, 255, 255, 0.86);
  border: 1px solid rgba(0, 0, 0, 0.06); border-radius: 28px;
  padding: 2rem; box-shadow: 0 14px 40px rgba(0, 0, 0, 0.05);
}
.flow-panel .kicker { color: var(--accent); font-size: 0.78rem; font-weight: 650; letter-spacing: 0.14em; text-transform: uppercase; }
.flow-panel h2 { font-size: clamp(1.7rem, 3vw, 2.3rem); letter-spacing: -0.03em; margin: 0.5rem 0 0.4rem; }
.flow-panel .lead { color: var(--muted); font-size: 1rem; margin: 0 0 1.6rem; max-width: 660px; }
.flow-rail { display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.8rem; }
.flow-step {
  position: relative; padding: 1rem; border-radius: 18px;
  background: #f5f5f7; border: 1px solid rgba(0, 0, 0, 0.04);
}
.flow-num {
  width: 1.75rem; height: 1.75rem; border-radius: 999px; background: var(--accent);
  color: #ffffff; font-size: 0.8rem; font-weight: 700;
  display: flex; align-items: center; justify-content: center; margin-bottom: 0.65rem;
}
.flow-step h4 { font-size: 0.92rem; margin: 0 0 0.3rem; font-weight: 650; }
.flow-step p { font-size: 0.82rem; line-height: 1.45; color: var(--muted); margin: 0; }

/* Dialog content */
.hiw-intro h3 { font-size: 1.5rem; margin: 0 0 0.4rem; letter-spacing: -0.03em; }
.hiw-intro p { color: var(--muted); margin: 0 0 1.1rem; line-height: 1.55; }
.hiw-chain { display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem; margin: 0 0 0.9rem; }
.hiw-chip { background: #eef4ff; color: #0a4fd0; border-radius: 999px; padding: 0.4rem 0.75rem; font-size: 0.8rem; font-weight: 600; }
.hiw-arrow { color: #a1a1a6; font-size: 0.85rem; }
.hiw-branch-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0 0 1.2rem; }
.flow-pill { font-size: 0.76rem; font-weight: 600; padding: 0.3rem 0.65rem; border-radius: 999px; }
.flow-pill.good { color: #1a8f3a; background: rgba(52, 199, 89, 0.12); border: 1px solid rgba(52, 199, 89, 0.2); }
.flow-pill.warn { color: #a86300; background: rgba(255, 159, 10, 0.13); border: 1px solid rgba(255, 159, 10, 0.22); }
.timeline { display: flex; flex-direction: column; gap: 0.85rem; margin-bottom: 1.2rem; }
.tl-item {
  display: flex; gap: 0.9rem; align-items: flex-start; background: #f5f5f7;
  border: 1px solid rgba(0, 0, 0, 0.04); border-radius: 18px; padding: 0.95rem 1.05rem;
}
.tl-dot {
  flex: 0 0 auto; width: 1.9rem; height: 1.9rem; border-radius: 999px;
  background: var(--accent); color: #ffffff; font-weight: 700; font-size: 0.85rem;
  display: flex; align-items: center; justify-content: center;
}
.tl-body h4 { margin: 0 0 0.2rem; font-size: 0.98rem; font-weight: 650; }
.tl-body p { margin: 0; color: var(--muted); font-size: 0.88rem; line-height: 1.5; }
.tl-foot { color: var(--subtle); font-size: 0.82rem; line-height: 1.5; }

/* Page headers and stats */
.page-head { margin: 1.2rem 0 1.4rem; }
.page-head .eyebrow { color: var(--accent); font-size: 0.78rem; font-weight: 650; letter-spacing: 0.14em; text-transform: uppercase; }
.page-head h1 { font-size: clamp(2rem, 4vw, 2.8rem); letter-spacing: -0.035em; margin: 0.35rem 0; }
.page-head p { color: var(--muted); font-size: 1.02rem; max-width: 760px; margin: 0; line-height: 1.5; }
.stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 1rem; margin: 1.2rem 0 1.4rem; }
.stat-card {
  background: rgba(255, 255, 255, 0.85); border: 1px solid rgba(0, 0, 0, 0.06);
  border-radius: 20px; padding: 1.1rem 1.2rem; box-shadow: 0 8px 22px rgba(0, 0, 0, 0.035);
}
.stat-label { color: var(--subtle); font-size: 0.74rem; font-weight: 650; letter-spacing: 0.08em; text-transform: uppercase; }
.stat-value { font-size: 1.45rem; font-weight: 700; letter-spacing: -0.03em; margin-top: 0.3rem; }
.stat-sub { color: var(--muted); font-size: 0.82rem; margin-top: 0.15rem; word-break: break-word; }

/* Status pills and badges */
.status-row { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.2rem 0 1rem; }
.status-pill {
  background: rgba(255, 255, 255, 0.78); border: 1px solid var(--border);
  border-radius: 999px; padding: 0.42rem 0.8rem; font-size: 0.82rem;
  font-weight: 550; color: #3a3a3c;
}
.status-pill .dot {
  display: inline-block; width: 0.45rem; height: 0.45rem; border-radius: 999px;
  background: #34c759; margin-right: 0.4rem; vertical-align: middle;
}
.status-pill .dot.amber { background: #ff9f0a; }
.doc-name { font-weight: 650; font-size: 1rem; letter-spacing: -0.01em; word-break: break-word; }
.doc-meta { color: var(--subtle); font-size: 0.82rem; margin-top: 0.15rem; word-break: break-word; }
.badge { display: inline-block; padding: 0.22rem 0.6rem; border-radius: 999px; font-size: 0.74rem; font-weight: 650; white-space: nowrap; }
.badge.ok { background: rgba(52, 199, 89, 0.12); color: #1a8f3a; }
.badge.warn { background: rgba(255, 159, 10, 0.14); color: #b26a00; }
.badge.kind { background: #eef2f7; color: #4a5568; }

/* Ask page */
.mode-badge {
  display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.75rem;
  font-weight: 650; padding: 0.28rem 0.65rem; border-radius: 999px; margin-bottom: 0.5rem;
}
.mode-badge.grounded { background: rgba(0, 113, 227, 0.09); color: #0062c4; }
.mode-badge.web { background: rgba(88, 86, 214, 0.11); color: #4a48c4; }
.mode-badge.local_weak { background: rgba(255, 159, 10, 0.13); color: #a86300; }
.mode-badge.general { background: rgba(255, 159, 10, 0.13); color: #a86300; }
.mode-badge.error { background: rgba(255, 59, 48, 0.1); color: #c4271e; }
.qa-question { font-weight: 650; font-size: 1.04rem; letter-spacing: -0.01em; color: var(--ink); line-height: 1.45; margin-bottom: 0.55rem; }
.trace-heading { margin-top: 0.95rem; margin-bottom: 0.35rem; font-size: 0.76rem; font-weight: 650; letter-spacing: 0.08em; text-transform: uppercase; color: var(--subtle); }
.trace-summary { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-bottom: 0.75rem; }
.trace-pill {
  font-size: 0.74rem; font-weight: 600; padding: 0.3rem 0.6rem;
  border-radius: 999px; background: #eef2f7; color: #4a5568;
}
.trace-pill.good { background: rgba(52, 199, 89, 0.12); color: #1a8f3a; }
.trace-pill.warn { background: rgba(255, 159, 10, 0.14); color: #a86300; }
.trace-pill.accent { background: rgba(0, 113, 227, 0.09); color: #0062c4; }
.doc-item {
  background: #f5f5f7; border: 1px solid rgba(0, 0, 0, 0.04);
  border-radius: 14px; padding: 0.85rem 1rem; margin-bottom: 0.6rem;
}
.doc-item-head { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; margin-bottom: 0.25rem; }
.doc-item-title { font-size: 0.9rem; font-weight: 650; color: var(--ink); overflow-wrap: anywhere; }
.doc-item-source { font-size: 0.75rem; color: var(--subtle); margin-bottom: 0.4rem; overflow-wrap: anywhere; }
.doc-item-source a { color: var(--accent); text-decoration: none; }
.doc-item-source a:hover { text-decoration: underline; }
.doc-item-snippet { font-size: 0.84rem; color: var(--muted); line-height: 1.55; }
.query-box {
  background: #f5f5f7; border: 1px solid rgba(0, 0, 0, 0.04);
  border-radius: 14px; padding: 0.8rem 0.95rem; font-size: 0.9rem;
  color: #3a3a3c; line-height: 1.55;
}
.query-box .label {
  display: block; font-size: 0.7rem; font-weight: 650; letter-spacing: 0.06em;
  text-transform: uppercase; color: var(--subtle); margin-bottom: 0.3rem;
}
.query-arrow { text-align: center; color: var(--subtle); padding: 0.3rem 0; font-size: 0.9rem; }
.answer-sources {
  display: flex; flex-wrap: wrap; gap: 0.45rem; align-items: center;
  margin-top: 1rem; padding-top: 0.85rem; border-top: 1px solid var(--border);
}
.answer-sources .src-label { font-size: 0.74rem; font-weight: 600; color: var(--subtle); margin-right: 0.2rem; }
.source-chip {
  display: inline-block; font-size: 0.78rem; color: #3a3a3c; padding: 0.3rem 0.65rem;
  border-radius: 999px; background: #f0f2f5; border: 1px solid rgba(0, 0, 0, 0.05);
  max-width: 300px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  text-decoration: none !important;
}
a.source-chip:hover { color: var(--ink); border-color: rgba(0, 0, 0, 0.16); }

/* Empty state / footer */
.empty-card {
  text-align: center; background: rgba(255, 255, 255, 0.82);
  border: 1px dashed rgba(0, 0, 0, 0.14); border-radius: 24px;
  padding: 2.2rem 1.5rem; margin: 1.1rem 0;
}
.empty-card h3 { margin: 0 0 0.4rem; font-size: 1.2rem; }
.empty-card p { margin: 0 auto; color: var(--muted); max-width: 560px; line-height: 1.55; }
.app-footer { text-align: center; color: var(--subtle); font-size: 0.82rem; margin-top: 3rem; line-height: 1.6; }

/* Streamlit widget polish */
div[data-baseweb="input"], div[data-baseweb="base-input"] { border-radius: 12px; }
div[data-baseweb="select"] > div { border-radius: 12px; }
[data-testid="stFileUploaderDropzone"] {
  border-radius: 18px; border: 1.5px dashed rgba(0, 0, 0, 0.16);
  background: rgba(255, 255, 255, 0.65); padding: 1.4rem;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: rgba(255, 255, 255, 0.84);
  border: 1px solid rgba(0, 0, 0, 0.06) !important;
  border-radius: 22px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.035);
}
[data-testid="stAlert"] { border-radius: 14px; }
[data-testid="stExpander"] details {
  border-radius: 14px; background: rgba(255, 255, 255, 0.72); border: 1px solid rgba(0, 0, 0, 0.06);
}
[data-testid="stStatusWidget"] { border-radius: 14px; }
.stTabs [data-baseweb="tab-list"] {
  gap: 0.35rem; background: rgba(0, 0, 0, 0.045); padding: 0.32rem; border-radius: 14px;
}
.stTabs [data-baseweb="tab"] { border-radius: 10px; padding: 0.5rem 0.95rem; font-weight: 600; height: auto; }
.stTabs [aria-selected="true"] { background: #ffffff; box-shadow: 0 1px 6px rgba(0, 0, 0, 0.08); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
div[role="dialog"] { border-radius: 24px; }

@media (max-width: 900px) {
  .flow-rail { grid-template-columns: 1fr; }
  .hero { padding-top: 2rem; }
}
"""

BRAND_HTML = """
<div class="brand">
  <svg width="28" height="28" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
    <defs>
      <linearGradient id="verity-gradient" x1="0" y1="0" x2="32" y2="32" gradientUnits="userSpaceOnUse">
        <stop stop-color="#2997FF"/><stop offset="1" stop-color="#6E5BFF"/>
      </linearGradient>
    </defs>
    <rect width="32" height="32" rx="9" fill="url(#verity-gradient)"/>
    <path d="M9 16.5l4.5 4.5L23 10.5" stroke="white" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
  </svg>
  <span>Verity</span>
</div>
"""

HERO_HTML = """
<section class="hero">
  <div class="eyebrow">Corrective RAG · Self-grading · Web fallback</div>
  <h1>Answers that check<br><span class="grad">their own work.</span></h1>
  <p class="sub">Verity retrieves from your sources, grades every passage for relevance, rewrites weak queries, and fills the gaps with live web search — then shows its sources. Bring any AI provider you like.</p>
</section>
"""

PROVIDER_STRIP_HTML = """
<div class="provider-block">
  <div class="caption">Works with the providers you already use. One key is enough; mix and match for answers, embeddings and web search.</div>
  <div class="provider-pills">
    <span class="provider-pill">OpenAI</span>
    <span class="provider-pill">Anthropic Claude</span>
    <span class="provider-pill">Google Gemini</span>
    <span class="provider-pill">OpenRouter</span>
    <span class="provider-pill">Groq</span>
    <span class="provider-pill">Mistral</span>
    <span class="provider-pill">DeepSeek</span>
    <span class="provider-pill">xAI</span>
    <span class="provider-pill">Together</span>
    <span class="provider-pill">Ollama</span>
    <span class="provider-pill">Tavily</span>
    <span class="provider-pill">DuckDuckGo</span>
    <span class="provider-pill">Custom URL</span>
  </div>
</div>
"""

FEATURES_HTML = """
<div class="feature-grid">
  <div class="feature-card">
    <div class="feature-icon">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>
    </div>
    <h3>Evidence first</h3>
    <p>Index a URL, PDF, TXT or Markdown file. Passages are embedded and retrieved by vector similarity from your own storage — no separate vector server needed.</p>
  </div>
  <div class="feature-card">
    <div class="feature-icon">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 7h16M4 12h10M4 17h7"/><path d="m16 14 2.5 2.5L22 13"/></svg>
    </div>
    <h3>Self-grading loop</h3>
    <p>Each passage is graded for relevance by your chosen model. Weak evidence triggers a rewritten query instead of a guess from thin context.</p>
  </div>
  <div class="feature-card">
    <div class="feature-icon">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/><path d="M3.8 12h16.4M12 3.5c2.2 2.3 3.3 5.3 3.3 8.5s-1.1 6.2-3.3 8.5c-2.2-2.3-3.3-5.3-3.3-8.5s1.1-6.2 3.3-8.5Z"/></svg>
    </div>
    <h3>Web fallback, your way</h3>
    <p>OpenRouter web search, Tavily, or keyless DuckDuckGo supplies fresh evidence when local sources fall short. Turn it off for local-only answers.</p>
  </div>
  <div class="feature-card">
    <div class="feature-icon">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 3h7l5 5v13H7z"/><path d="M14 3v5h5M10 13h6M10 17h6"/></svg>
    </div>
    <h3>Inspectable trace</h3>
    <p>Open any workflow step to review retrieved passages, grading decisions, rewritten queries, web results and the final sources.</p>
  </div>
</div>
"""

FLOW_SECTION_HTML = """
<div class="flow-panel">
  <div class="kicker">The corrective loop</div>
  <h2>From question to a checked answer.</h2>
  <p class="lead">Five steps, plus a recovery path that runs only when the evidence is weak.</p>
  <div class="flow-rail">
    <div class="flow-step">
      <div class="flow-num">1</div>
      <h4>Add sources</h4>
      <p>Index a URL or upload PDF, TXT or Markdown files.</p>
    </div>
    <div class="flow-step">
      <div class="flow-num">2</div>
      <h4>Retrieve</h4>
      <p>Vector search finds the closest passages for your question.</p>
    </div>
    <div class="flow-step">
      <div class="flow-num">3</div>
      <h4>Grade</h4>
      <p>Each passage is marked relevant or weak by your model.</p>
    </div>
    <div class="flow-step">
      <div class="flow-num">4</div>
      <h4>Recover</h4>
      <p>Weak evidence triggers a query rewrite and web search.</p>
    </div>
    <div class="flow-step">
      <div class="flow-num">5</div>
      <h4>Answer</h4>
      <p>The answer is written from the evidence and cites its sources.</p>
    </div>
  </div>
</div>
"""

HOW_IT_WORKS_HTML = """
<div class="hiw-intro">
  <h3>From question to a checked answer.</h3>
  <p>Verity checks its own evidence before it writes an answer. Here is the full flow, including the recovery path that runs when local evidence is weak.</p>
</div>
<div class="hiw-chain">
  <span class="hiw-chip">Question</span><span class="hiw-arrow">→</span>
  <span class="hiw-chip">Retrieve</span><span class="hiw-arrow">→</span>
  <span class="hiw-chip">Grade relevance</span><span class="hiw-arrow">→</span>
  <span class="hiw-chip">Rewrite query</span><span class="hiw-arrow">→</span>
  <span class="hiw-chip">Web search</span><span class="hiw-arrow">→</span>
  <span class="hiw-chip">Answer</span>
</div>
<div class="hiw-branch-row">
  <span class="flow-pill good">Sufficient evidence → answer directly</span>
  <span class="flow-pill warn">Weak evidence → rewrite + web search</span>
</div>
<div class="timeline">
  <div class="tl-item">
    <div class="tl-dot">1</div>
    <div class="tl-body">
      <h4>Add your sources</h4>
      <p>Index a URL, PDF, TXT or Markdown file on the Sources page. Text is extracted and split into overlapping chunks, then embedded with your chosen provider. Built-in offline embeddings work too.</p>
    </div>
  </div>
  <div class="tl-item">
    <div class="tl-dot">2</div>
    <div class="tl-body">
      <h4>Retrieve candidate passages</h4>
      <p>Your question is embedded with the same model and compared against indexed passages from your sources. Stored locally in SQLite or PostgreSQL — no separate vector server is needed. The closest passages become candidates.</p>
    </div>
  </div>
  <div class="tl-item">
    <div class="tl-dot">3</div>
    <div class="tl-body">
      <h4>Grade every passage</h4>
      <p>Your answer model grades each candidate against the question with a structured yes or no. Only clear mismatches are filtered. If at least one passage is relevant, Verity goes straight to the answer.</p>
    </div>
  </div>
  <div class="tl-item">
    <div class="tl-dot">4</div>
    <div class="tl-body">
      <h4>Recover when evidence is weak</h4>
      <p>If no passage passes the grade, Verity rewrites your question into a search-optimized query and searches the web with OpenRouter Web Search, Tavily or DuckDuckGo. If web search is off or fails, it falls back to the best local passages, or general knowledge — clearly labelled.</p>
    </div>
  </div>
  <div class="tl-item">
    <div class="tl-dot">5</div>
    <div class="tl-body">
      <h4>Answer with sources</h4>
      <p>The answer is written from the best evidence by your chosen model, with numbered citations. Every answer lists its sources: local documents with page numbers, or links to web pages. Change any provider in Settings at any time.</p>
    </div>
  </div>
</div>
<div class="tl-foot">Mix providers freely: an OpenRouter answer model with OpenAI embeddings and Tavily search, for example. Keys stay in your browser session, environment variables or Streamlit secrets.</div>
"""

FOOTER_HTML = """
<div class="app-footer">Verity · Corrective RAG · Bring your own provider · Answers always show their sources.</div>
"""
