"""Cross-platform responsive Web Dashboard & REST API for JobKingoAI (desktop, mobile, tablet)."""

from __future__ import annotations

import asyncio
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from jobkingoai import __app_name__, __version__
from jobkingoai.chat import route_chat_message
from jobkingoai.config import AppConfig
from jobkingoai.database import JobDatabase
from jobkingoai.followup import draft_followup_email, send_followup_email
from jobkingoai.interview import generate_interview_prep
from jobkingoai.job_fetcher import fetch_latest_jobs
from jobkingoai.llm import LLMClient
from jobkingoai.logging_config import get_logger
from jobkingoai.matcher import apply_fast_match, compute_fast_match

logger = get_logger("jobkingoai.web")

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>JobKingoAI Dashboard</title>
  <style>
    :root {
      --bg: #0b1020; --card: #131a2e; --border: #232d4b;
      --text: #e5e7eb; --muted: #9ca3af; --accent: #38bdf8;
      --green: #34d399; --yellow: #fbbf24; --red: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }
    header {
      padding: 14px 20px; border-bottom: 1px solid var(--border);
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
      background: #0f1629; position: sticky; top: 0; z-index: 20;
    }
    .brand { font-weight: 700; font-size: 1.1rem; color: var(--accent); }
    nav { display: flex; flex-wrap: wrap; gap: 8px; }
    nav button {
      background: var(--card); color: var(--text); border: 1px solid var(--border);
      padding: 8px 12px; border-radius: 8px; cursor: pointer; font-size: 0.9rem;
    }
    nav button.active { background: var(--accent); color: #061224; border-color: var(--accent); font-weight: 600; }
    main { max-width: 1200px; margin: 0 auto; padding: 16px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 16px; }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px;
    }
    .metric-val { font-size: 1.6rem; font-weight: 700; color: var(--accent); }
    .metric-lbl { font-size: 0.82rem; color: var(--muted); }
    .pipeline {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px;
    }
    .stage-col { background: #0f1629; border: 1px solid var(--border); border-radius: 10px; padding: 10px; min-height: 140px; }
    .stage-col h4 { margin: 0 0 8px; font-size: 0.9rem; color: var(--accent); display: flex; justify-content: space-between; }
    .app-item { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 8px; margin-bottom: 8px; font-size: 0.85rem; }
    .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }
    input, select, textarea {
      background: #0f1629; color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 10px; font-size: 0.92rem;
    }
    input[type="text"], textarea { flex: 1; min-width: 180px; }
    .btn {
      background: var(--accent); color: #061224; border: none; border-radius: 8px;
      padding: 8px 14px; font-weight: 600; cursor: pointer;
    }
    .btn-sm { padding: 4px 8px; font-size: 0.8rem; }
    .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; background: #1e293b; color: var(--accent); }
    .hidden { display: none; }
    .chat-box { max-height: 360px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; margin-bottom: 10px; }
    .msg { padding: 10px 12px; border-radius: 10px; max-width: 85%; white-space: pre-wrap; }
    .msg.user { align-self: flex-end; background: #1d4ed8; color: #fff; }
    .msg.assistant { align-self: flex-start; background: #1e293b; border: 1px solid var(--border); }
    @media (max-width: 640px) {
      header { padding: 10px 12px; }
      main { padding: 10px; }
      nav button { padding: 6px 10px; font-size: 0.82rem; }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">JobKingoAI Dashboard</div>
    <nav id="tabs">
      <button class="active" onclick="showTab('overview', this)">Overview & Pipeline</button>
      <button onclick="showTab('jobs', this)">Jobs</button>
      <button onclick="showTab('chat', this)">AI Chat</button>
      <button onclick="showTab('interview', this)">Interview Prep</button>
      <button onclick="showTab('followups', this)">Follow-Ups</button>
    </nav>
  </header>
  <main>
    <section id="tab-overview">
      <div class="grid" id="metrics"></div>
      <div class="card" style="margin-bottom:14px;">
        <strong>Top Matched Skills:</strong> <span id="top-skills" class="muted">Loading...</span>
      </div>
      <h3>Application Pipeline</h3>
      <div class="pipeline" id="pipeline"></div>
    </section>

    <section id="tab-jobs" class="hidden">
      <div class="row">
        <input id="search-q" type="text" placeholder="Search live jobs (e.g. python, fastapi, react)..." />
        <button class="btn" onclick="searchJobs()">Search Live</button>
      </div>
      <div id="jobs-list"></div>
    </section>

    <section id="tab-chat" class="hidden">
      <div class="card">
        <div class="chat-box" id="chat-box"></div>
        <div class="row">
          <input id="chat-in" type="text" placeholder="Ask AI about jobs, profile updates, interview prep..." onkeydown="if(event.key==='Enter')sendChat()" />
          <button class="btn" onclick="sendChat()">Send</button>
        </div>
      </div>
    </section>

    <section id="tab-interview" class="hidden">
      <div class="row">
        <select id="prep-job-select"></select>
        <button class="btn" onclick="runInterviewPrep()">Generate Prep Kit</button>
      </div>
      <div id="prep-out" class="card">Select a job and click Generate Prep Kit.</div>
    </section>

    <section id="tab-followups" class="hidden">
      <div id="followups-list"></div>
    </section>
  </main>

  <script>
    function showTab(name, btn) {
      document.querySelectorAll('main section').forEach(s => s.classList.add('hidden'));
      document.getElementById('tab-' + name).classList.remove('hidden');
      document.querySelectorAll('#tabs button').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
    }

    async function api(url, opts) {
      const r = await fetch(url, opts);
      return await r.json();
    }

    async function loadAll() {
      const [analytics, apps, jobs, hist, fups] = await Promise.all([
        api('/api/analytics'),
        api('/api/applications'),
        api('/api/jobs'),
        api('/api/chat/history'),
        api('/api/followups'),
      ]);

      document.getElementById('metrics').innerHTML = [
        ['Total Jobs', analytics.total_jobs],
        ['High Match (70%+)', analytics.high_match],
        ['Applications', analytics.total_apps],
        ['Interviews', analytics.interviews],
        ['Response Rate', analytics.response_rate_pct + '%'],
        ['Avg Match Score', analytics.avg_applied_match_score + '%'],
      ].map(([l, v]) => `<div class="card"><div class="metric-val">${v}</div><div class="metric-lbl">${l}</div></div>`).join('');

      document.getElementById('top-skills').innerHTML =
        (analytics.top_matched_skills || []).map(s => `<span class="pill">${s}</span>`).join(' ') || 'None yet';

      const stages = ['Saved', 'Dry-Run', 'Emailed', 'Applied', 'Interview', 'Offer'];
      document.getElementById('pipeline').innerHTML = stages.map(st => {
        const items = apps.filter(a => a.status === st);
        return `<div class="stage-col"><h4><span>${st}</span><span>${items.length}</span></h4>` +
          items.map(a => `
            <div class="app-item">
              <strong>${a.job_title}</strong><br/>
              <span class="metric-lbl">${a.company} (${a.match_score}%)</span><br/>
              <select onchange="updateStage(${a.id}, this.value)" style="margin-top:6px;width:100%">
                ${stages.concat(['Rejected']).map(opt => `<option value="${opt}" ${opt===a.status?'selected':''}>${opt}</option>`).join('')}
              </select>
            </div>`).join('') + `</div>`;
      }).join('');

      document.getElementById('jobs-list').innerHTML = jobs.slice(0, 30).map((j, i) => `
        <div class="card" style="margin-bottom:10px;">
          <div class="row" style="justify-content:space-between;margin-bottom:4px;">
            <strong>#${i+1} ${j.title} @ ${j.company}</strong>
            <span class="pill">${j.match_score}% match</span>
          </div>
          <div class="metric-lbl">${j.location} | ${j.apply_email || 'Web URL'} | Exp: ${j.experience_fit || 'N/A'} | Salary: ${j.salary_fit || 'N/A'}</div>
          <div style="margin-top:6px;font-size:0.84rem;">Matched: ${(j.matched_skills||[]).join(', ') || 'None'}</div>
        </div>`).join('') || '<div class="card">No jobs cached yet.</div>';

      document.getElementById('prep-job-select').innerHTML = jobs.slice(0, 25).map((j, i) =>
        `<option value="${i+1}">#${i+1} ${j.title} @ ${j.company}</option>`).join('');

      const box = document.getElementById('chat-box');
      box.innerHTML = hist.map(m => `<div class="msg ${m.role}">${m.content}</div>`).join('');
      box.scrollTop = box.scrollHeight;

      document.getElementById('followups-list').innerHTML = fups.map(a => `
        <div class="card" style="margin-bottom:10px;">
          <strong>${a.job_title} @ ${a.company}</strong> (${a.apply_email}) - Status: ${a.status}
          <div style="margin-top:8px;"><button class="btn btn-sm" onclick="sendFollowup(${a.id})">Send Follow-Up</button></div>
        </div>`).join('') || '<div class="card">No emailed applications ready for follow-up yet.</div>';
    }

    async function updateStage(id, status) {
      await api('/api/applications/status', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({id, status})
      });
      await loadAll();
    }

    async function searchJobs() {
      const q = document.getElementById('search-q').value || 'python';
      await api('/api/search', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({query: q})
      });
      await loadAll();
    }

    async function sendChat() {
      const inp = document.getElementById('chat-in');
      const msg = inp.value.trim();
      if (!msg) return;
      inp.value = '';
      await api('/api/chat', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({message: msg})
      });
      await loadAll();
    }

    async function runInterviewPrep() {
      const idx = parseInt(document.getElementById('prep-job-select').value || '1', 10);
      const data = await api('/api/interview', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({job_index: idx})
      });
      document.getElementById('prep-out').innerHTML = `
        <h4>Pitch</h4><p>${data.pitch || ''}</p>
        <h4>Technical Questions</h4><ul>${(data.technical_questions||[]).map(q=>`<li>${q}</li>`).join('')}</ul>
        <h4>Behavioral Questions (STAR)</h4><ul>${(data.behavioral_questions||[]).map(q=>`<li>${q}</li>`).join('')}</ul>
        <h4>System Design</h4><p>${data.system_design_prompt || ''}</p>`;
    }

    async function sendFollowup(appId) {
      const res = await api('/api/followups/send', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({app_id: appId})
      });
      alert(res.message || 'Done');
      await loadAll();
    }

    loadAll();
  </script>
</body>
</html>
"""


class WebAppContext:
    """Shared state for the JobKingoAI web dashboard server."""

    def __init__(self, config: Optional[AppConfig] = None, db: Optional[JobDatabase] = None) -> None:
        self.config = config or AppConfig.load()
        self.db = db or JobDatabase()
        self.llm = LLMClient(self.config)
        self.lock = threading.RLock()


def dispatch_web_request(
    ctx: WebAppContext,
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
) -> Tuple[int, str, Any]:
    """Pure request dispatcher shared by HTTP handler and in-process tests."""
    clean_path = urlparse(path).path
    if method == "GET":
        if clean_path == "/":
            return 200, "text/html; charset=utf-8", DASHBOARD_HTML
        if clean_path == "/api/health":
            return 200, "application/json; charset=utf-8", {"app": __app_name__, "version": __version__, "status": "ok"}
        if clean_path == "/api/analytics":
            return 200, "application/json; charset=utf-8", ctx.db.get_analytics()
        if clean_path == "/api/jobs":
            jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
            enriched = []
            for j in jobs:
                m = compute_fast_match(ctx.config.profile, j)
                d = j.to_dict()
                d["experience_fit"] = m.experience_fit
                d["salary_fit"] = m.salary_fit
                d["skill_evidence"] = m.skill_evidence
                enriched.append(d)
            return 200, "application/json; charset=utf-8", enriched
        if clean_path == "/api/applications":
            apps = [
                {
                    "id": a.id,
                    "job_id": a.job_id,
                    "job_title": a.job_title,
                    "company": a.company,
                    "apply_email": a.apply_email,
                    "match_score": a.match_score,
                    "status": a.status,
                    "updated_at": a.updated_at,
                }
                for a in ctx.db.list_applications()
            ]
            return 200, "application/json; charset=utf-8", apps
        if clean_path == "/api/chat/history":
            return 200, "application/json; charset=utf-8", ctx.db.get_chat_history(limit=30)
        if clean_path == "/api/followups":
            cands = [
                {
                    "id": a.id,
                    "job_title": a.job_title,
                    "company": a.company,
                    "apply_email": a.apply_email,
                    "status": a.status,
                }
                for a in ctx.db.list_followup_candidates(days_old=0)
            ]
            return 200, "application/json; charset=utf-8", cands
        return 404, "application/json; charset=utf-8", {"error": "Not found"}

    if method == "POST":
        data = body or {}
        if clean_path == "/api/applications/status":
            app_id = int(data.get("id", 0))
            status = str(data.get("status", "")).strip()
            if app_id and status:
                ctx.db.update_application_status(app_id, status)
                return 200, "application/json; charset=utf-8", {"ok": True}
            return 400, "application/json; charset=utf-8", {"ok": False, "error": "id and status required"}
        if clean_path == "/api/search":
            q = str(data.get("query", "python")).strip() or "python"
            jobs, warnings = asyncio.run(fetch_latest_jobs(query=q, remote_only=ctx.config.profile.preferred_remote))
            scored = apply_fast_match(ctx.config.profile, jobs)
            ctx.db.upsert_jobs(scored)
            return 200, "application/json; charset=utf-8", {"count": len(scored), "warnings": warnings}
        if clean_path == "/api/chat":
            msg = str(data.get("message", "")).strip()
            if not msg:
                return 400, "application/json; charset=utf-8", {"error": "Empty message"}
            ctx.db.add_chat_message("user", msg)
            jobs = ctx.db.list_jobs()
            hist = ctx.db.get_chat_history(limit=12)
            act = asyncio.run(route_chat_message(msg, ctx.llm, profile=ctx.config.profile, jobs=jobs, history=hist))
            if act.reply:
                ctx.db.add_chat_message("assistant", act.reply, action=act.action)
            return 200, "application/json; charset=utf-8", {"action": act.action, "reply": act.reply, "suggestions": act.suggestions}
        if clean_path == "/api/interview":
            idx = max(1, int(data.get("job_index", 1))) - 1
            jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
            if idx >= len(jobs):
                return 404, "application/json; charset=utf-8", {"error": "Job not found"}
            job = jobs[idx]
            prep = asyncio.run(generate_interview_prep(ctx.config.profile, job, ctx.llm))
            ctx.db.save_interview_session(job.id, job.title, job.company, prep)
            return 200, "application/json; charset=utf-8", prep
        if clean_path == "/api/followups/send":
            app_id = int(data.get("app_id", 0))
            apps = [a for a in ctx.db.list_applications() if a.id == app_id]
            if not apps:
                return 404, "application/json; charset=utf-8", {"ok": False, "message": "Application not found"}
            app = apps[0]
            subj, fbody = asyncio.run(draft_followup_email(ctx.config.profile, app, ctx.llm))
            ok, message = send_followup_email(ctx.config.smtp, app, subj, fbody, ctx.config.profile, ctx.db)
            return 200, "application/json; charset=utf-8", {"ok": ok, "message": message}
        return 404, "application/json; charset=utf-8", {"error": "Not found"}

    return 405, "application/json; charset=utf-8", {"error": "Method not allowed"}


def _make_handler(ctx: WebAppContext):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            logger.info(format % args)

        def _send_response(self, status: int, content_type: str, payload: Any) -> None:
            raw = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {}

        def do_GET(self) -> None:  # noqa: N802
            with ctx.lock:
                status, ctype, payload = dispatch_web_request(ctx, "GET", self.path)
            self._send_response(status, ctype, payload)

        def do_POST(self) -> None:  # noqa: N802
            body = self._read_json()
            with ctx.lock:
                status, ctype, payload = dispatch_web_request(ctx, "POST", self.path, body)
            self._send_response(status, ctype, payload)

    return Handler


def create_web_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    config: Optional[AppConfig] = None,
    db: Optional[JobDatabase] = None,
) -> Tuple[ThreadingHTTPServer, WebAppContext]:
    """Create a ThreadingHTTPServer for the JobKingoAI web dashboard."""
    ctx = WebAppContext(config=config, db=db)
    server = ThreadingHTTPServer((host, port), _make_handler(ctx))
    return server, ctx


def run_web_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    config: Optional[AppConfig] = None,
    db: Optional[JobDatabase] = None,
) -> None:
    """Start the responsive web dashboard server until interrupted."""
    server, _ = create_web_server(host=host, port=port, config=config, db=db)
    url = f"http://{host}:{server.server_address[1]}"
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
