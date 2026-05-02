"""
AI-Based Notes Summarizer — Generative AI Academic Project
Demonstrates AI-powered text summarization using NLP techniques.
"""

import streamlit as st
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from collections import Counter
import math, re, io, time, textwrap
from datetime import datetime

# ── Optional imports with graceful fallback ──
try:
    from PyPDF2 import PdfReader
    HAS_PDF = True
except ImportError:
    HAS_PDF = False

try:
    from docx import Document
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.units import mm
    from reportlab.lib.colors import HexColor
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PILLOW = True
except ImportError:
    HAS_PILLOW = False


# ════════════════════════════════════════════════════════════
# AGENT 2 — BACKEND ENGINE
# ════════════════════════════════════════════════════════════

@st.cache_resource
def setup_nltk():
    for pkg in ['punkt', 'punkt_tab', 'stopwords']:
        nltk.download(pkg, quiet=True)
    return True


def extract_from_pdf(f):
    if not HAS_PDF:
        raise ImportError("PyPDF2 required: pip install PyPDF2")
    reader = PdfReader(f)
    parts = [p.extract_text() for p in reader.pages if p.extract_text()]
    if not parts:
        raise ValueError("PDF is empty or image-only.")
    return "\n".join(parts).strip()


def extract_from_docx(f):
    if not HAS_DOCX:
        raise ImportError("python-docx required: pip install python-docx")
    doc = Document(f)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    if not parts:
        raise ValueError("DOCX is empty.")
    return "\n".join(parts).strip()


def extract_from_txt(f):
    c = f.read()
    return (c.decode("utf-8", errors="replace") if isinstance(c, bytes) else c).strip()


def extract_text(uploaded):
    name = uploaded.name.lower()
    if name.endswith(".pdf"):
        return extract_from_pdf(uploaded)
    elif name.endswith(".docx"):
        return extract_from_docx(uploaded)
    elif name.endswith(".txt"):
        return extract_from_txt(uploaded)
    raise ValueError(f"Unsupported type: .{name.rsplit('.',1)[-1]}")


class AISummarizer:
    """Multi-feature extractive summarization engine using TF-IDF."""

    def __init__(self):
        setup_nltk()
        self.stop_words = set(stopwords.words("english"))

    def _clean(self, text):
        return re.sub(r"[ \t]+", " ", re.sub(r"\n+", "\n", text)).strip()

    def _sentences(self, text):
        return [s.strip() for s in sent_tokenize(text) if len(word_tokenize(s)) >= 4]

    def _tf(self, text):
        words = [w for w in word_tokenize(text.lower()) if w.isalnum() and w not in self.stop_words and len(w) > 1]
        freq = Counter(words)
        mx = max(freq.values(), default=1)
        return {w: c / mx for w, c in freq.items()}

    def _idf(self, sents):
        n = len(sents)
        df = {}
        for s in sents:
            for w in set(word_tokenize(s.lower())):
                if w.isalnum() and w not in self.stop_words:
                    df[w] = df.get(w, 0) + 1
        return {w: math.log((n + 1) / (v + 1)) + 1 for w, v in df.items()}

    def _score(self, sent, tf, idf, pos, total):
        words = [w for w in word_tokenize(sent.lower()) if w.isalnum() and len(w) > 1]
        if not words:
            return 0.0
        tfidf = sum(tf.get(w, 0) * idf.get(w, 0) for w in words) / len(words)
        p = 1.0 if pos == 0 else (0.8 if pos < total * 0.15 else (0.5 if pos < total * 0.3 else (0.4 if pos >= total * 0.85 else 0.2)))
        wc = len(words)
        ln = 1.0 if 10 <= wc <= 30 else (0.6 if 5 <= wc <= 45 else 0.3)
        raw = sent.split()
        ent = min(sum(1 for w in raw[1:] if w and w[0].isupper() and w.lower() not in self.stop_words) / max(len(words), 1), 1.0)
        num = min(sum(1 for w in words if any(c.isdigit() for c in w)) / max(len(words), 1) * 3, 1.0)
        return tfidf * 0.40 + p * 0.25 + ln * 0.10 + ent * 0.15 + num * 0.10

    def extract_keywords(self, text, top_n=10):
        words = [w for w in word_tokenize(text.lower()) if w.isalnum() and w not in self.stop_words and len(w) > 2]
        return [w for w, _ in Counter(words).most_common(top_n)]

    def reading_time(self, word_count):
        mins = word_count / 200
        if mins < 1:
            return "< 1 min"
        return f"~{int(round(mins))} min"

    def summarize(self, text, mode="short", word_limit=None):
        text = self._clean(text)
        orig_wc = len(word_tokenize(text))
        if orig_wc < 20:
            return dict(summary=text, original_words=orig_wc, summary_words=orig_wc,
                        compression=0.0, sentences_analyzed=0, sentences_selected=0,
                        keywords=self.extract_keywords(text, 5),
                        reading_time_orig=self.reading_time(orig_wc),
                        reading_time_summ=self.reading_time(orig_wc))

        sents = self._sentences(text)
        if len(sents) <= 2:
            joined = " ".join(sents)
            sw = len(word_tokenize(joined))
            return dict(summary=joined, original_words=orig_wc, summary_words=sw,
                        compression=0.0, sentences_analyzed=len(sents), sentences_selected=len(sents),
                        keywords=self.extract_keywords(text), reading_time_orig=self.reading_time(orig_wc),
                        reading_time_summ=self.reading_time(sw))

        tf = self._tf(text)
        idf = self._idf(sents)
        scored = [(i, s, self._score(s, tf, idf, i, len(sents))) for i, s in enumerate(sents)]
        ratio = {"short": 0.25, "detailed": 0.55, "bullet": 0.35}.get(mode, 0.3)
        n = max(1, min(int(len(sents) * ratio), len(sents)))
        ranked = sorted(scored, key=lambda x: x[2], reverse=True)[:n]
        selected = [s for _, s, _ in sorted(ranked, key=lambda x: x[0])]

        if word_limit and word_limit > 0:
            limited, cnt = [], 0
            for s in selected:
                sw = len(word_tokenize(s))
                if cnt + sw <= word_limit:
                    limited.append(s)
                    cnt += sw
                elif not limited:
                    limited.append(s)
                    break
                else:
                    break
            selected = limited

        summary = "\n".join(f"• {s}" for s in selected) if mode == "bullet" else " ".join(selected)
        sw = len(word_tokenize(summary))
        comp = round(((orig_wc - sw) / orig_wc) * 100, 1) if orig_wc > 0 else 0.0
        return dict(summary=summary, original_words=orig_wc, summary_words=sw,
                    compression=comp, sentences_analyzed=len(sents), sentences_selected=len(selected),
                    keywords=self.extract_keywords(text),
                    reading_time_orig=self.reading_time(orig_wc),
                    reading_time_summ=self.reading_time(sw))


# ── Export helpers ──

def export_pdf(summary_text, mode_label):
    if not HAS_REPORTLAB:
        return None
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=25*mm, bottomMargin=20*mm, leftMargin=20*mm, rightMargin=20*mm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("Title2", parent=styles["Title"], fontSize=20, textColor=HexColor("#667EEA"), spaceAfter=12)
    sub_style = ParagraphStyle("Sub", parent=styles["Normal"], fontSize=10, textColor=HexColor("#94a3b8"), spaceAfter=20)
    body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=11, leading=18, spaceAfter=8)
    story = [
        Paragraph("AI Notes Summarizer — Summary", title_style),
        Paragraph(f"Mode: {mode_label} &nbsp;|&nbsp; Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", sub_style),
        Spacer(1, 8),
    ]
    for line in summary_text.split("\n"):
        story.append(Paragraph(line.replace("•", "&#8226;"), body_style))
    doc.build(story)
    buf.seek(0)
    return buf


def export_png(summary_text, mode_label):
    if not HAS_PILLOW:
        return None
    W, pad = 900, 40
    try:
        font = ImageFont.truetype("arial.ttf", 16)
        title_font = ImageFont.truetype("arial.ttf", 24)
        small_font = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
        title_font = font
        small_font = font
    lines = textwrap.fill(summary_text, width=80).split("\n")
    line_h = 26
    H = pad * 2 + 80 + len(lines) * line_h + 40
    img = Image.new("RGB", (W, max(H, 300)), "#0E1117")
    draw = ImageDraw.Draw(img)
    # gradient header bar
    for y in range(70):
        r = int(15 + y * 0.5)
        g = int(12 + y * 0.3)
        b = int(40 + y * 1.2)
        draw.line([(0, y), (W, y)], fill=(r, g, b))
    draw.text((pad, 18), "AI Notes Summarizer", fill="#667EEA", font=title_font)
    draw.text((pad, 50), f"Mode: {mode_label}  |  {datetime.now().strftime('%Y-%m-%d %H:%M')}", fill="#94a3b8", font=small_font)
    y = 90
    for line in lines:
        draw.text((pad, y), line, fill="#E2E8F0", font=font)
        y += line_h
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


# ════════════════════════════════════════════════════════════
# AGENT 3 — FRONTEND UI
# ════════════════════════════════════════════════════════════

def get_theme_css(dark=True):
    if dark:
        bg, bg2, text, muted, card, border = "#0E1117", "#1A1D29", "#E2E8F0", "#94a3b8", "#141722", "rgba(102,126,234,.18)"
    else:
        bg, bg2, text, muted, card, border = "#F8FAFC", "#FFFFFF", "#1E293B", "#64748B", "#FFFFFF", "rgba(102,126,234,.15)"
    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] {{ font-family:'Inter',sans-serif; }}
    .block-container {{ padding-top:1.5rem; max-width:1100px; }}

    .app-header {{
        text-align:center; padding:2.5rem 1rem 1.5rem; margin-bottom:1.5rem;
        background:linear-gradient(135deg,#0f0c29,#302b63,#24243e);
        border-radius:20px; border:1px solid {border}; position:relative; overflow:hidden;
    }}
    .app-header::before {{
        content:''; position:absolute; top:-50%;left:-50%; width:200%;height:200%;
        background:radial-gradient(circle,rgba(102,126,234,.1) 0%,transparent 70%);
        animation:pulse 6s ease-in-out infinite;
    }}
    @keyframes pulse {{ 0%,100%{{transform:scale(1)}} 50%{{transform:scale(1.05)}} }}
    .app-header h1 {{
        font-size:2.4rem; font-weight:800; margin:0; position:relative;
        background:linear-gradient(135deg,#667eea,#a78bfa,#f093fb);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    }}
    .app-header p {{ color:#94a3b8; font-size:1.05rem; margin:.6rem 0 0; position:relative; }}
    .badge {{
        display:inline-block; background:linear-gradient(135deg,#667eea33,#764ba233);
        color:#a78bfa; padding:4px 14px; border-radius:20px; font-size:.75rem;
        font-weight:600; letter-spacing:.5px; margin-top:.8rem;
        border:1px solid rgba(167,139,250,.25); position:relative;
    }}

    .stat-row {{ display:flex; gap:12px; margin:1rem 0; flex-wrap:wrap; }}
    .stat-card {{
        flex:1; min-width:120px;
        background:linear-gradient(135deg,{card},{bg2});
        border:1px solid {border}; border-radius:14px; padding:1rem;
        text-align:center; transition:transform .2s,border-color .2s;
    }}
    .stat-card:hover {{ transform:translateY(-2px); border-color:rgba(102,126,234,.4); }}
    .stat-value {{
        font-size:1.5rem; font-weight:700;
        background:linear-gradient(135deg,#667eea,#a78bfa);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    }}
    .stat-label {{ font-size:.75rem; color:{muted}; margin-top:4px; text-transform:uppercase; letter-spacing:.5px; }}

    .summary-box {{
        background:linear-gradient(135deg,{card},{bg2});
        border:1px solid {border}; border-radius:16px; padding:1.8rem;
        margin:1rem 0; line-height:1.8; font-size:1rem; color:{text};
        position:relative; overflow:hidden; white-space:pre-wrap;
    }}
    .summary-box::before {{
        content:''; position:absolute; top:0;left:0; width:4px;height:100%;
        background:linear-gradient(180deg,#667eea,#a78bfa,#f093fb); border-radius:4px 0 0 4px;
    }}

    .kw-chip {{
        display:inline-block; background:linear-gradient(135deg,#667eea22,#764ba222);
        color:#a78bfa; padding:4px 12px; border-radius:12px; font-size:.8rem;
        margin:3px 4px; border:1px solid rgba(167,139,250,.2); font-weight:500;
    }}

    .how-card {{
        background:linear-gradient(135deg,{card},{bg2});
        border:1px solid {border}; border-radius:14px;
        padding:1.2rem; text-align:center; height:100%;
    }}
    .how-icon {{ font-size:2rem; margin-bottom:.5rem; }}
    .how-title {{ font-weight:600; color:{text}; font-size:.95rem; margin-bottom:.3rem; }}
    .how-desc {{ color:{muted}; font-size:.82rem; line-height:1.5; }}

    section[data-testid="stSidebar"] {{
        background:linear-gradient(180deg,#0f1019,#161822);
        border-right:1px solid {border};
    }}
    .stButton>button {{ border-radius:12px; font-weight:600; transition:all .25s; }}
    .stDownloadButton>button {{ border-radius:12px; font-weight:600; }}
    .stTabs [data-baseweb="tab-list"] {{ gap:8px; }}
    .stTabs [data-baseweb="tab"] {{ border-radius:10px 10px 0 0; padding:10px 24px; font-weight:500; }}

    .footer {{
        text-align:center; padding:2rem 0 1rem; color:#475569;
        font-size:.8rem; border-top:1px solid {border}; margin-top:3rem;
    }}
    </style>"""


def render_header():
    st.markdown("""
    <div class="app-header">
        <h1>🧠 AI Notes Summarizer</h1>
        <p>Transform lengthy documents into concise, intelligent summaries</p>
        <div class="badge">✦ POWERED BY NLP &amp; GENERATIVE AI CONCEPTS</div>
    </div>""", unsafe_allow_html=True)


def render_stats(r):
    st.markdown(f"""
    <div class="stat-row">
        <div class="stat-card"><div class="stat-value">{r['original_words']:,}</div><div class="stat-label">Original Words</div></div>
        <div class="stat-card"><div class="stat-value">{r['summary_words']:,}</div><div class="stat-label">Summary Words</div></div>
        <div class="stat-card"><div class="stat-value">{r['compression']}%</div><div class="stat-label">Compressed</div></div>
        <div class="stat-card"><div class="stat-value">{r['sentences_selected']}/{r['sentences_analyzed']}</div><div class="stat-label">Sentences Kept</div></div>
        <div class="stat-card"><div class="stat-value">{r['reading_time_orig']}</div><div class="stat-label">Original Read</div></div>
        <div class="stat-card"><div class="stat-value">{r['reading_time_summ']}</div><div class="stat-label">Summary Read</div></div>
    </div>""", unsafe_allow_html=True)


def render_keywords(keywords):
    chips = "".join(f'<span class="kw-chip">{kw}</span>' for kw in keywords)
    st.markdown(f"**🔑 Keywords:** {chips}", unsafe_allow_html=True)


def render_how():
    st.markdown("### 🔬 How It Works")
    cols = st.columns(4)
    steps = [
        ("📥", "Input", "Paste text or upload PDF, DOCX, TXT documents"),
        ("🔍", "Analysis", "NLP tokenizes text and calculates TF-IDF word importance"),
        ("🧠", "AI Scoring", "Multi-feature model scores sentences by position, entities & keywords"),
        ("📄", "Output", "Top sentences selected, ordered, and formatted as your summary"),
    ]
    for col, (ico, title, desc) in zip(cols, steps):
        with col:
            st.markdown(f'<div class="how-card"><div class="how-icon">{ico}</div>'
                        f'<div class="how-title">{title}</div><div class="how-desc">{desc}</div></div>',
                        unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        st.markdown("---")
        dark = st.toggle("🌙 Dark Mode", value=True, key="dark_mode")
        st.markdown("---")
        mode = st.radio("📋 Summary Mode",
                        ["Short Summary", "Detailed Summary", "Bullet Points"],
                        help="Short ≈ 25% · Detailed ≈ 55% · Bullets ≈ 35%")
        mode_map = {"Short Summary": "short", "Detailed Summary": "detailed", "Bullet Points": "bullet"}
        st.markdown("---")
        use_limit = st.checkbox("🔢 Set word limit")
        word_limit = st.slider("Max words", 20, 500, 100, 10) if use_limit else None
        st.markdown("---")
        st.markdown("### 📖 About")
        st.markdown("Uses **TF-IDF** and **multi-feature scoring** for AI-powered extractive summarization.")
        st.markdown("---")
        st.markdown('<div style="text-align:center;color:#475569;font-size:.75rem">Generative AI Project © 2026</div>',
                    unsafe_allow_html=True)
    return mode_map[mode], word_limit, dark


# ════════════════════════════════════════════════════════════
# AGENT 4 — INTEGRATION & MAIN
# ════════════════════════════════════════════════════════════

def main():
    st.set_page_config(page_title="AI Notes Summarizer", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

    mode, word_limit, dark = render_sidebar()
    st.markdown(get_theme_css(dark), unsafe_allow_html=True)
    render_header()

    summarizer = AISummarizer()
    mode_labels = {"short": "📝 Short Summary", "detailed": "📖 Detailed Summary", "bullet": "📌 Bullet Points"}

    # ── Input ──
    tab_text, tab_file = st.tabs(["📝  Text Input", "📁  File Upload"])
    with tab_text:
        input_text = st.text_area("Paste your notes or text below:", height=220,
                                  placeholder="Enter or paste the text you want to summarize...\n\nTip: More text → better results.",
                                  key="text_input")
    with tab_file:
        uploaded = st.file_uploader("Upload a document", type=["pdf", "docx", "txt"], key="file_input")
        if uploaded:
            st.success(f"📎 **{uploaded.name}** ({uploaded.size/1024:.1f} KB)")

    # ── Summarize button ──
    st.markdown("")
    c = st.columns([1, 2, 1])
    with c[1]:
        go = st.button("✨  Summarize Now", use_container_width=True, type="primary")

    # ── Processing ──
    if go:
        src = ""
        if uploaded:
            try:
                with st.spinner("📄 Extracting text..."):
                    src = extract_text(uploaded)
            except Exception as e:
                st.error(f"❌ {e}")
                return
        elif input_text and input_text.strip():
            src = input_text.strip()

        if not src:
            st.warning("⚠️ Please enter text or upload a document.")
            return
        if len(word_tokenize(src)) < 10:
            st.warning("⚠️ Text is too short. Provide more content.")
            return

        bar = st.progress(0, "🧠 Initializing AI engine...")
        time.sleep(0.25)
        bar.progress(25, "🔍 Analyzing text structure...")
        time.sleep(0.25)
        bar.progress(50, "📊 Computing TF-IDF scores...")
        time.sleep(0.25)
        bar.progress(75, "🧠 Selecting optimal sentences...")
        result = summarizer.summarize(src, mode=mode, word_limit=word_limit)
        bar.progress(100, "✅ Done!")
        time.sleep(0.3)
        bar.empty()
        st.session_state["result"] = result
        st.session_state["mode"] = mode

    # ── Output ──
    if "result" in st.session_state:
        r = st.session_state["result"]
        m = st.session_state.get("mode", mode)
        st.markdown("---")
        st.markdown(f"### {mode_labels.get(m, '📄 Summary')}")
        render_stats(r)

        if r.get("keywords"):
            render_keywords(r["keywords"])

        html = r["summary"].replace("\n", "<br>")
        st.markdown(f'<div class="summary-box">{html}</div>', unsafe_allow_html=True)

        # Action buttons — row 1
        c1, c2, c3, c4 = st.columns(4)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        ml = mode_labels.get(m, "Summary")

        with c1:
            st.download_button("⬇️ Download TXT", r["summary"],
                               f"summary_{ts}.txt", "text/plain", use_container_width=True)
        with c2:
            pdf_buf = export_pdf(r["summary"], ml)
            if pdf_buf:
                st.download_button("📕 Download PDF", pdf_buf,
                                   f"summary_{ts}.pdf", "application/pdf", use_container_width=True)
            else:
                st.button("📕 PDF (need reportlab)", disabled=True, use_container_width=True)
        with c3:
            png_buf = export_png(r["summary"], ml)
            if png_buf:
                st.download_button("🖼️ Download PNG", png_buf,
                                   f"summary_{ts}.png", "image/png", use_container_width=True)
            else:
                st.button("🖼️ PNG (need pillow)", disabled=True, use_container_width=True)
        with c4:
            if st.button("📋 Copy to Clipboard", use_container_width=True):
                st.code(r["summary"], language=None)
                st.info("👆 Select all (Ctrl+A) → Copy (Ctrl+C)")

        # Re-summarize
        rc = st.columns([1, 2, 1])
        with rc[1]:
            st.button("🔄  Re-summarize", use_container_width=True,
                      on_click=lambda: st.session_state.pop("result", None))

    # ── How it works & footer ──
    st.markdown("---")
    render_how()
    st.markdown("""<div class="footer">
        Built with ❤️ using Python, Streamlit &amp; NLP &nbsp;|&nbsp;
        AI-Based Notes Summarizer &nbsp;|&nbsp; Generative AI Project © 2026
    </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
