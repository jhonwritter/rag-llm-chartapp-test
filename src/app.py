import gradio as gr
from rag_chain import RAGPipeline
from config import Config
import logging
import base64
import os
from typing import List, Tuple

# ── Logo: embed as base64 so it works in HTML blocks regardless of Gradio's
#    file-serving restrictions. Searched in several candidate locations.
def _load_logo_b64(filename: str) -> str:
    _src_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(_src_dir, "..", "assets", filename),
        os.path.join(_src_dir, "assets", filename),
        os.path.join(os.getcwd(), "assets", filename),
        os.path.join(os.getcwd(), filename),
    ]
    for path in candidates:
        path = os.path.normpath(path)
        if os.path.exists(path):
            ext = os.path.splitext(path)[1].lstrip(".").lower()
            mime = {"png": "image/png", "jpg": "image/jpeg",
                    "jpeg": "image/jpeg", "svg": "image/svg+xml"}.get(ext, "image/png")
            with open(path, "rb") as f:
                data = base64.b64encode(f.read()).decode("utf-8")
            logging.info(f"Logo loaded from: {path}")
            return f"data:{mime};base64,{data}"
    logging.warning(f"Logo not found. Tried: {[os.path.normpath(p) for p in candidates]}")
    return ""

# Also keep a plain file path for the Gradio avatar_images parameter
def _find_logo_path(filename: str) -> str | None:
    _src_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(_src_dir, "..", "assets", filename),
        os.path.join(_src_dir, "assets", filename),
        os.path.join(os.getcwd(), "assets", filename),
    ]
    for path in candidates:
        path = os.path.normpath(path)
        if os.path.exists(path):
            return path
    return None

LOGO_DATA_URI = _load_logo_b64("FCNCA.png")
LOGO_PATH     = _find_logo_path("FCNCA.png")

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;1,9..40,300&family=DM+Serif+Display:ital@0;1&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
    --navy:        #0B1F3A;
    --navy-mid:    #132847;
    --navy-light:  #1E3A5F;
    --gold:        #C9A84C;
    --gold-light:  #E8C97A;
    --gold-pale:   #F5EDD6;
    --white:       #FFFFFF;
    --off-white:   #F7F8FA;
    --slate:       #64748B;
    --slate-light: #94A3B8;
    --border:      #E2E8F0;
    --border-dark: #CBD5E1;
    --shadow-sm:   0 1px 3px rgba(11,31,58,0.08), 0 1px 2px rgba(11,31,58,0.06);
    --shadow-md:   0 4px 16px rgba(11,31,58,0.10), 0 2px 6px rgba(11,31,58,0.06);
    --shadow-lg:   0 10px 40px rgba(11,31,58,0.14), 0 4px 12px rgba(11,31,58,0.08);
    --radius-sm:   8px;
    --radius-md:   12px;
    --radius-lg:   18px;
    --radius-xl:   24px;
    --font-main:   'DM Sans', system-ui, sans-serif;
    --font-display:'DM Serif Display', Georgia, serif;
    --transition:  all 0.22s cubic-bezier(0.4, 0, 0.2, 1);
}

body, .gradio-container {
    background: var(--off-white) !important;
    font-family: var(--font-main) !important;
    min-height: 100vh;
}

.gradio-container {
    max-width: 1100px !important;
    margin: 0 auto !important;
    padding: 0 !important;
}

footer { display: none !important; }
.contain { padding: 0 !important; }

/* ── Topbar ── */
#topbar {
    background: var(--navy);
    padding: 0 2rem;
    display: flex;
    align-items: center;
    height: 64px;
    position: sticky;
    top: 0;
    z-index: 100;
    box-shadow: 0 2px 12px rgba(11,31,58,0.25);
}

#topbar-inner {
    width: 100%;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.nav-brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

/* FIX 1 — logo ring: explicit fixed size, no overflow clipping on the ring
   itself so the image is never cropped by Gradio's container hierarchy */
.nav-logo-ring {
    width: 42px;
    height: 42px;
    border-radius: 50%;
    border: 2px solid var(--gold);
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    background: var(--navy-mid);
    overflow: hidden;
}

.nav-logo-ring img {
    width: 38px !important;
    height: 38px !important;
    border-radius: 50% !important;
    object-fit: cover !important;
    display: block !important;
}

.nav-wordmark {
    display: flex;
    flex-direction: column;
    line-height: 1.1;
}

.nav-wordmark-top {
    font-family: var(--font-display);
    font-size: 1.1rem;
    color: var(--white);
    letter-spacing: 0.01em;
}

.nav-wordmark-sub {
    font-size: 0.65rem;
    color: var(--gold);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    font-weight: 500;
}

.nav-badge {
    background: rgba(201,168,76,0.15);
    border: 1px solid rgba(201,168,76,0.35);
    color: var(--gold-light);
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 4px 12px;
    border-radius: 100px;
}

/* ── Page body ── */
#page-body {
    padding: 2rem 2rem 3rem;
    display: flex;
    flex-direction: column;
    gap: 1.25rem;
}

/* ── Intro banner ── */
#intro-banner {
    background: linear-gradient(135deg, var(--navy) 0%, var(--navy-light) 100%);
    border-radius: var(--radius-xl);
    padding: 2rem 2.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 2rem;
    box-shadow: var(--shadow-lg);
    position: relative;
    overflow: hidden;
}

#intro-banner::before {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 200px; height: 200px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(201,168,76,0.15) 0%, transparent 70%);
    pointer-events: none;
}

.intro-text h1 {
    font-family: var(--font-display);
    font-size: clamp(1.4rem, 3vw, 2rem);
    color: var(--white);
    line-height: 1.2;
    margin-bottom: 0.5rem;
}

.intro-text h1 em { color: var(--gold-light); font-style: italic; }

.intro-text p {
    font-size: 0.9rem;
    color: var(--slate-light);
    max-width: 460px;
    line-height: 1.6;
}

.intro-stats { display: flex; gap: 2rem; flex-shrink: 0; }

.stat-pill { text-align: center; position: relative; z-index: 1; }

.stat-pill .stat-num {
    font-family: var(--font-display);
    font-size: 1.6rem;
    color: var(--gold-light);
    display: block;
    line-height: 1;
}

.stat-pill .stat-label {
    font-size: 0.65rem;
    color: var(--slate-light);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 4px;
    display: block;
}

/* ── Main layout ── */
#main-layout {
    display: grid;
    grid-template-columns: 1fr 280px;
    gap: 1.25rem;
    align-items: start;
}

/* ── Chat panel ── */
#chat-panel {
    background: var(--white);
    border-radius: var(--radius-xl);
    border: 1px solid var(--border);
    box-shadow: var(--shadow-md);
    overflow: hidden;
    display: flex;
    flex-direction: column;
}

.chat-panel-header {
    background: var(--white);
    border-bottom: 1px solid var(--border);
    padding: 1rem 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.chat-panel-title {
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--slate);
}

.live-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: #22C55E;
    box-shadow: 0 0 0 3px rgba(34,197,94,0.2);
    display: inline-block;
    margin-right: 6px;
    animation: pulse-dot 2s ease-in-out infinite;
}

@keyframes pulse-dot {
    0%, 100% { opacity: 1; box-shadow: 0 0 0 3px rgba(34,197,94,0.2); }
    50%       { opacity: 0.7; box-shadow: 0 0 0 6px rgba(34,197,94,0.08); }
}

/* ── Chatbot window ── */
#chatbot-window {
    border: none !important;
    box-shadow: none !important;
    border-radius: 0 !important;
    background: var(--off-white) !important;
    min-height: 460px !important;
    max-height: 58vh !important;
}

#chatbot-window .message-wrap {
    padding: 1.25rem 1.5rem !important;
}

/* ─────────────────────────────────────────────────────────────
   FIX 2 — User bubble: visible white text
   Gradio v4 wraps bubbles in several div layers; we target all
   of them with the broadest selector set possible.
   ───────────────────────────────────────────────────────────── */

/* Outer row alignment — push user bubble to the right */
#chatbot-window .message-row.user-row {
    justify-content: flex-end !important;
}

/* FIX 3 — Bubble width: fit-content so short questions stay compact */
#chatbot-window .message-row.user-row .bubble-wrap,
#chatbot-window div[data-testid="user"] {
    max-width: 72% !important;
    width: fit-content !important;
    margin-left: auto !important;
}

/* The actual bubble container */
#chatbot-window .message-row.user-row .bubble-wrap .message,
#chatbot-window div[data-testid="user"] .message,
#chatbot-window .message.user {
    background: var(--navy) !important;
    color: #FFFFFF !important;
    border-radius: var(--radius-lg) var(--radius-lg) 4px var(--radius-lg) !important;
    padding: 0.8rem 1.05rem !important;
    font-size: 0.9rem !important;
    line-height: 1.55 !important;
    box-shadow: 0 2px 8px rgba(11,31,58,0.22) !important;
    width: fit-content !important;
    max-width: 100% !important;
}

/* Force every child text node white — Gradio sometimes resets p/span colour */
#chatbot-window .message-row.user-row .bubble-wrap .message *,
#chatbot-window div[data-testid="user"] .message *,
#chatbot-window .message.user * {
    color: #FFFFFF !important;
    background: transparent !important;
}

/* ── Bot bubble ── */
#chatbot-window .message-row.bot-row .bubble-wrap,
#chatbot-window div[data-testid="bot"] {
    max-width: 82% !important;
    width: fit-content !important;
}

#chatbot-window .message-row.bot-row .bubble-wrap .message,
#chatbot-window div[data-testid="bot"] .message,
#chatbot-window .message.bot {
    background: var(--white) !important;
    color: #1E293B !important;
    border-radius: var(--radius-lg) var(--radius-lg) var(--radius-lg) 4px !important;
    padding: 0.85rem 1.1rem !important;
    font-size: 0.9rem !important;
    line-height: 1.6 !important;
    border: 1px solid var(--border) !important;
    box-shadow: var(--shadow-sm) !important;
    width: fit-content !important;
    max-width: 100% !important;
}

#chatbot-window .message-row.bot-row .bubble-wrap .message *,
#chatbot-window div[data-testid="bot"] .message * {
    color: #1E293B !important;
}

/* ── Input dock ── */
#input-dock {
    border-top: 1px solid var(--border);
    padding: 1rem 1.25rem 1.1rem;
    background: var(--white);
}

#input-dock > .gap {
    display: flex !important;
    flex-direction: column !important;
    gap: 0.65rem !important;
    width: 100% !important;
}

/* ── Textbox ── */
#msg-input {
    width: 100% !important;
}

/* #msg-input label { display: none !important; } */

#msg-input .block,
#msg-input .wrap {
    padding: 0 !important;
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}

#msg-input textarea {
    font-family: var(--font-main) !important;
    font-size: 0.925rem !important;
    color: #1E293B !important;
    background: var(--off-white) !important;
    border: 1.5px solid var(--border-dark) !important;
    border-radius: var(--radius-md) !important;
    padding: 0.8rem 1rem !important;
    resize: none !important;
    transition: var(--transition) !important;
    min-height: 68px !important;
    max-height: 130px !important;
    width: 100% !important;
    display: block !important;
    box-sizing: border-box !important;
    line-height: 1.5 !important;
}

#msg-input textarea:focus {
    border-color: var(--navy-light) !important;
    box-shadow: 0 0 0 3px rgba(30,58,95,0.12) !important;
    background: var(--white) !important;
    outline: none !important;
}

#msg-input textarea::placeholder { color: var(--slate-light) !important; }

.action-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    flex-wrap: wrap;
}

#wiki-check label {
    font-size: 0.8rem !important;
    color: var(--slate) !important;
    font-weight: 500 !important;
    display: flex !important;
    align-items: center !important;
    gap: 6px !important;
    cursor: pointer !important;
}

#wiki-check input[type="checkbox"] {
    accent-color: var(--navy) !important;
    width: 15px !important;
    height: 15px !important;
}

.btn-row { display: flex; gap: 0.5rem; margin-left: auto; }

#clear-btn {
    background: transparent !important;
    color: var(--slate) !important;
    border: 1.5px solid var(--border-dark) !important;
    border-radius: var(--radius-sm) !important;
    font-size: 0.8rem !important;
    font-family: var(--font-main) !important;
    font-weight: 500 !important;
    padding: 0.5rem 1rem !important;
    transition: var(--transition) !important;
    cursor: pointer !important;
}

#clear-btn:hover {
    background: var(--off-white) !important;
    border-color: var(--slate) !important;
    color: #1E293B !important;
}

#send-btn {
    background: var(--navy) !important;
    color: var(--white) !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    font-size: 0.85rem !important;
    font-family: var(--font-main) !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.4rem !important;
    transition: var(--transition) !important;
    cursor: pointer !important;
    letter-spacing: 0.02em !important;
    box-shadow: 0 2px 8px rgba(11,31,58,0.22) !important;
}

#send-btn:hover {
    background: var(--navy-light) !important;
    box-shadow: 0 4px 14px rgba(11,31,58,0.30) !important;
    transform: translateY(-1px) !important;
}

#send-btn:active { transform: translateY(0) !important; }

/* ── Sidebar ── */
#sidebar { display: flex; flex-direction: column; gap: 1rem; }

.sidebar-card {
    background: var(--white);
    border-radius: var(--radius-lg);
    border: 1px solid var(--border);
    box-shadow: var(--shadow-sm);
    overflow: hidden;
}

.sidebar-card-header {
    padding: 0.85rem 1.1rem 0;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--slate);
}

.sidebar-card-body { padding: 0.6rem 0.85rem 0.85rem; }

.example-q-btn {
    width: 100%;
    background: var(--off-white) !important;
    color: #1E293B !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    font-size: 0.8rem !important;
    font-family: var(--font-main) !important;
    font-weight: 400 !important;
    text-align: left !important;
    padding: 0.6rem 0.75rem !important;
    margin-bottom: 0.4rem !important;
    transition: var(--transition) !important;
    cursor: pointer !important;
    line-height: 1.4 !important;
}

.example-q-btn:hover {
    background: var(--gold-pale) !important;
    border-color: var(--gold) !important;
    color: var(--navy) !important;
    transform: translateX(2px) !important;
}

/* Sources */
.sources-block {
    margin-top: 0.75rem;
    padding-top: 0.6rem;
    border-top: 1px dashed var(--border-dark);
    font-size: 0.78rem;
    color: var(--slate);
}

.sources-block strong {
    display: block;
    margin-bottom: 0.25rem;
    color: var(--slate);
    font-weight: 600;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
}

.source-item { padding: 2px 0; color: var(--slate); }

.gold-divider {
    height: 2px;
    background: linear-gradient(90deg, var(--gold) 0%, transparent 100%);
    border-radius: 2px;
    margin: 0.4rem 1.1rem 0.5rem;
    opacity: 0.5;
}

.tip-item {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    padding: 0.4rem 0;
    font-size: 0.78rem;
    color: var(--slate);
    line-height: 1.45;
    border-bottom: 1px solid var(--off-white);
}

.tip-item:last-child { border-bottom: none; }
.tip-icon { font-size: 0.85rem; flex-shrink: 0; margin-top: 1px; }

/* ── Responsive ── */
@media (max-width: 900px) {
    #main-layout { grid-template-columns: 1fr; }
    #sidebar { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
    #intro-banner { flex-direction: column; align-items: flex-start; gap: 1.25rem; padding: 1.5rem; }
    .intro-stats { width: 100%; justify-content: flex-start; gap: 1.5rem; }
}

@media (max-width: 600px) {
    #page-body { padding: 1rem 1rem 2rem; }
    #topbar { padding: 0 1rem; }
    .nav-wordmark-top { font-size: 0.95rem; }
    #intro-banner { display: none; }
    #sidebar { grid-template-columns: 1fr; }
    .action-row { flex-direction: column; align-items: stretch; }
    .btn-row { margin-left: 0; justify-content: flex-end; }
    #chatbot-window { min-height: 360px !important; max-height: 50vh !important; }
}
"""


class ChatbotUI:
    def __init__(self):
        self.rag = RAGPipeline()
        self.setup_interface()

    def respond(self, message: str, history: List[Tuple[str, str]], use_wikipedia: bool) -> str:
        try:
            answer, sources = self.rag.query(message, use_wikipedia=use_wikipedia)
            response = answer
            if sources:
                response += "\n\n<div class='sources-block'><strong>📎 Sources</strong>"
                for src in sources:
                    response += f"<div class='source-item'>· {src}</div>"
                response += "</div>"
            logging.info(f"Q: {message} | sources: {len(sources) if sources else 0}")
            return response
        except Exception as e:
            logging.error(f"Error processing query: {e}")
            return "⚠️ I encountered an error processing your request. Please try again."

    def setup_interface(self):
        with gr.Blocks(css=custom_css, theme=gr.themes.Base(), title="FCBInsight") as demo:

            # FIX 1 — logo rendered via base64 data URI embedded at startup;
            # never relies on Gradio's /file= endpoint which can return 403.
            gr.HTML(f"""
            <nav id="topbar">
              <div id="topbar-inner">
                <div class="nav-brand">
                  <div class="nav-logo-ring">
                    <img src="{LOGO_DATA_URI}"
                         alt="FCB Logo"
                         width="38" height="38" />
                  </div>
                  <div class="nav-wordmark">
                    <span class="nav-wordmark-top">FCBInsight</span>
                    <span class="nav-wordmark-sub">First Citizens Bank · AI Assistant</span>
                  </div>
                </div>
                <span class="nav-badge">RAG · Powered</span>
              </div>
            </nav>
            """)

            with gr.Column(elem_id="page-body"):

                gr.HTML("""
                <div id="intro-banner">
                  <div class="intro-text">
                    <h1>Welcome to <em>InsightCore</em> — your knowledge engine.</h1>
                    <p>Ask questions about First Citizens Bank's policies and documents,
                       and explore knowledge — all from one place.</p>
                  </div>
                  <div class="intro-stats">
                    <div class="stat-pill">
                      <span class="stat-num">PDF</span>
                      <span class="stat-label">Indexed</span>
                    </div>
                    <div class="stat-pill">
                      <span class="stat-num">Web</span>
                      <span class="stat-label">Sources</span>
                    </div>
                    <div class="stat-pill">
                      <span class="stat-num">Wiki</span>
                      <span class="stat-label">Fallback</span>
                    </div>
                  </div>
                </div>
                """)

                with gr.Row(elem_id="main-layout"):

                    # ── Chat panel ──
                    with gr.Column(elem_id="chat-panel", scale=3):
                        gr.HTML("""
                        <div class="chat-panel-header">
                          <span class="chat-panel-title">
                            <span class="live-dot"></span>Live Session
                          </span>
                          <span style="font-size:0.72rem;color:#94A3B8;font-weight:500;">
                            Powered by Groq · Llama 3.3
                          </span>
                        </div>
                        """)

                        chatbot = gr.Chatbot(
                            elem_id="chatbot-window",
                            bubble_full_width=False,   # keeps bubbles content-width
                            avatar_images=(None, LOGO_PATH),
                            render_markdown=True,
                            show_label=False,
                            height=460,
                        )

                        with gr.Column(elem_id="input-dock"):
                            msg = gr.Textbox(
                                placeholder="Ask about your documents or any topic…",
                                show_label=False,
                                elem_id="msg-input",
                                autofocus=True,
                                lines=2,
                                max_lines=5,
                            )
                            with gr.Row(elem_classes="action-row"):
                                wiki_checkbox = gr.Checkbox(
                                    label="Include Wikipedia",
                                    value=False,
                                    elem_id="wiki-check",
                                    interactive=True,
                                )
                                clear_btn = gr.Button("Clear", size="sm", elem_id="clear-btn", scale=1)
                                send_btn  = gr.Button("Send →", variant="primary", size="sm", elem_id="send-btn", scale=1)

                    # ── Sidebar ──
                    with gr.Column(elem_id="sidebar", scale=1):

                        with gr.Column(elem_classes="sidebar-card"):
                            gr.HTML("""
                            <div class="sidebar-card-header">Example Questions</div>
                            <div class="gold-divider"></div>
                            """)
                            with gr.Column(elem_classes="sidebar-card-body"):
                                example_questions = [
                                    "What is this document about?",
                                    "How does the bank define Personal Information?",
                                    "How does First Citizens Bank collect my personal information?",
                                    "Who is the author?",
                                    "How long does the bank retain my personal information?",
                                    "Explain quantum computing",
                                ]
                                example_btns = []
                                for q in example_questions:
                                    btn = gr.Button(q, size="sm", elem_classes="example-q-btn")
                                    example_btns.append(btn)

                        with gr.Column(elem_classes="sidebar-card"):
                            gr.HTML("""
                            <div class="sidebar-card-header">Tips</div>
                            <div class="gold-divider"></div>
                            <div class="sidebar-card-body">
                              <div class="tip-item">
                                <span class="tip-icon">📄</span>
                                <span>Ask about specific sections of the privacy statement.</span>
                              </div>
                              <div class="tip-item">
                                <span class="tip-icon">🌐</span>
                                <span>Toggle <strong>Wikipedia</strong> to enrich answers with general knowledge.</span>
                              </div>
                              <div class="tip-item">
                                <span class="tip-icon">🔍</span>
                                <span>Be specific — detailed questions get better answers.</span>
                              </div>
                              <div class="tip-item">
                                <span class="tip-icon">🗑️</span>
                                <span>Use <strong>Clear</strong> to start a fresh conversation.</span>
                              </div>
                            </div>
                            """)

            # ── Event wiring ──
            def respond_fn(history, message, use_wiki):
                if not message or not message.strip():
                    return history, ""
                history = history or []
                history.append((message, None))
                bot_response = self.respond(message, history, use_wiki)
                history[-1] = (message, bot_response)
                return history, ""

            msg.submit(respond_fn, [chatbot, msg, wiki_checkbox], [chatbot, msg])
            send_btn.click(respond_fn, [chatbot, msg, wiki_checkbox], [chatbot, msg])
            clear_btn.click(lambda: (None, ""), None, [chatbot, msg], queue=False)

            for btn in example_btns:
                btn.click(
                    lambda x: x, [btn], [msg], queue=False
                ).then(
                    respond_fn, [chatbot, msg, wiki_checkbox], [chatbot, msg]
                )

        self.interface = demo

    def launch(self):
        self.interface.launch(
            server_name="0.0.0.0",
            allowed_paths=["./"],
            server_port=7861,
            share=True,
        )


if __name__ == "__main__":
    chatbot = ChatbotUI()
    chatbot.launch()