# 🤖 Autonomous AI Research Agent

A production-grade multi-agent AI system that researches any topic using a
**Plan → Research → Critique** pipeline powered by Groq's ultra-fast LLM API.

🌐 **Live Demo:** https://autonomous-ai-agent-n80y.onrender.com/ui  
📄 **API Docs:** https://autonomous-ai-agent-n80y.onrender.com/docs

---

## ✨ Features

- 🗂️ **Planner Agent** — Breaks complex questions into structured research plans
- 🔍 **Researcher Agent** — Searches web using multiple specialized tools
- 🧐 **Critic Agent** — Scores answers 0-10, improves them if needed
- ⚡ **Streaming** — Words appear in real-time like ChatGPT
- 🧠 **Memory** — Remembers past conversations per session
- 🚀 **Research Cache** — 10x faster on repeated queries
- 🛡️ **Production Ready** — Rate limiting, logging, error handling

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| LLM | [Groq API](https://groq.com) (LLaMA 3) |
| Backend | [FastAPI](https://fastapi.tiangolo.com) |
| Search | Tavily, Wikipedia, ArXiv, DuckDuckGo |
| Memory | JSON Store (upgradeable to MongoDB) |
| Deploy | [Render.com](https://render.com) |
| Frontend | Vanilla HTML/CSS/JS |

---

## 🏗️ Architecture
    User Query
        ↓
    FastAPI Backend
        ↓
┌─────────────────────────────────────┐
│           Agent Pipeline            │
│                                     │
│  1. PlannerAgent                    │
│     └─ Breaks query into sub-tasks  │
│         ↓                           │
│  2. ResearcherAgent                 │
│     ├─ Tavily Search (web)          │
│     ├─ Wikipedia (encyclopedic)     │
│     ├─ ArXiv (academic papers)      │
│     └─ LLM Knowledge (fallback)     │
│         ↓                           │
│  3. CriticAgent                     │
│     ├─ Scores answer (0-10)         │
│     ├─ Identifies gaps              │
│     └─ Improves or retries          │
└─────────────────────────────────────┘
            ↓
Streaming Response → User



### Open in Browser
Chat UI  → http://localhost:8000/ui
API Docs → http://localhost:8000/docs
Health   → http://localhost:8000/api/v1/health


---

## 🔧 Available Research Tools

| Tool | API Key | Best For |
|---|---|---|
| Tavily Search | Required | Current web research |
| Wikipedia | None needed | Definitions, history |
| ArXiv | None needed | Academic papers, AI/ML |
| DuckDuckGo | None needed | Fallback web search |
| LLM Knowledge | None needed | Quick facts |

---

## 🐳 Docker

```bash
# Run with Docker Compose
docker compose up --build

# Or build manually
docker build -t autonomous-agent .
docker run -p 8000:8000 --env-file .env autonomous-agent
```

---

## 🧪 Testing

```bash
# Run full test suite
python test_pipeline.py

# Test specific endpoints
curl http://localhost:8000/api/v1/health

curl -X POST http://localhost:8000/api/v1/agent/run \
  -H "Content-Type: application/json" \
  -d '{"query": "What is machine learning?"}'
```

---

## 🚀 Deployment

### Deploy to Render (Recommended)

1. Fork this repo
2. Create account at [render.com](https://render.com)
3. New Web Service → Connect your repo
4. Set environment variables in Render dashboard
5. Deploy — get a live URL in ~3 minutes

See [Render deployment guide](#) for detailed steps.

### Deploy with Docker

```bash
docker compose up --build
```

---

## 📈 Roadmap

- [ ] MongoDB integration for persistent memory
- [ ] API key authentication
- [ ] React frontend with better UX
- [ ] More research tools (News API, Calculator)
- [ ] Analytics dashboard
- [ ] Multi-user support

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

##  Acknowledgments

- [Groq](https://groq.com) — Ultra-fast LLM inference
- [FastAPI](https://fastapi.tiangolo.com) — Modern Python web framework
- [Tavily](https://tavily.com) — AI-optimized search API
- [Render](https://render.com) — Simple cloud deployment

---
