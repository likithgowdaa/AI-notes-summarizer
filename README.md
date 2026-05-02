# 🧠 AI-Based Notes Summarizer

> **Generative AI Academic Project** — An intelligent text summarization app powered by NLP & AI.

## Features

| Feature | Description |
|---------|-------------|
| Multi-format Input | Text paste, PDF, DOCX, TXT upload |
| 3 Summary Modes | Short, Detailed, Bullet Points |
| Word Limit Control | Adjustable slider for output length |
| Keyword Extraction | Top keywords from input text |
| Reading Time | Estimated read time for original & summary |
| Compression Analytics | Word count, compression %, sentences kept |
| Export Options | Download as TXT, PDF, or PNG image |
| Copy to Clipboard | One-click copy support |
| Dark/Light Mode | Toggle between themes |
| Premium UI | Gradient header, animated cards, glassmorphism |

## AI Techniques

- **TF-IDF** — Term Frequency × Inverse Document Frequency for word importance
- **Positional Scoring** — Sentence position weighting
- **Entity Detection** — Proper noun & named entity density
- **Length Normalization** — Prefer information-dense sentences
- **Extractive Summarization** — Select the most important original sentences

## Architecture

```
Input (Text/File) → Text Extraction → Preprocessing → Sentence Tokenization
  → TF-IDF + Multi-Feature Scoring → Sentence Selection → Output / Export
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the application
streamlit run app.py
```

Opens at **http://localhost:8501**

## Dependencies

```
pip install streamlit PyPDF2 python-docx nltk reportlab pillow
```

## Project Structure

```
AI Based Notes Summarizer/
├── app.py                  # Complete application (single file)
├── requirements.txt        # Python dependencies
├── README.md               # Documentation
└── .streamlit/
    └── config.toml         # Theme configuration
```

## Agent Roles

| Agent | Role | Scope |
|-------|------|-------|
| 1 | Product Architect | Requirements, architecture, data flow |
| 2 | Backend Engineer | Text extraction, TF-IDF engine, exports |
| 3 | Frontend Engineer | Streamlit UI, CSS, theming, layout |
| 4 | Integration Engineer | Wiring, testing, error handling |

## License

Academic Project © 2026
