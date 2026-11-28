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
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <title>JobKingoAI</title>
  <style>
    :root {
      --bg: #000000;
      --surface: #09090b;
      --surface-2: #111114;
      --border: rgba(255, 255, 255, 0.11);
      --border-strong: rgba(255, 255, 255, 0.24);
      --text: #fafafa;
      --text-secondary: #a1a1aa;
      --text-muted: #71717a;
      --inv-bg: #ffffff;
      --inv-text: #000000;
      --ease: cubic-bezier(0.16, 1, 0.3, 1);
      --mono: "SF Mono", "JetBrains Mono", ui-monospace, Menlo, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", sans-serif;
    }
    * { box-sizing: border-box; -webkit-font-smoothing: antialiased; }
    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--sans);
      font-weight: 400;
      font-size: 14px;
      line-height: 1.55;
      letter-spacing: -0.005em;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 30;
      background: rgba(0, 0, 0, 0.82);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      border-bottom: 1px solid var(--border);
    }
    .header-inner {
      max-width: 1240px;
      margin: 0 auto;
      padding: 12px 20px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 15px;
      font-weight: 500;
      letter-spacing: -0.02em;
      color: var(--text);
    }
    .brand-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--inv-bg);
      box-shadow: 0 0 12px rgba(255, 255, 255, 0.55);
    }
    .brand-sub {
      font-family: var(--mono);
      font-size: 11px;
      color: var(--text-muted);
      padding: 2px 7px;
      border: 1px solid var(--border);
      border-radius: 999px;
    }
    nav {
      display: flex;
      align-items: center;
      gap: 4px;
      overflow-x: auto;
      scrollbar-width: none;
    }
    nav::-webkit-scrollbar { display: none; }
    nav button {
      background: transparent;
      color: var(--text-secondary);
      border: 1px solid transparent;
      padding: 7px 13px;
      border-radius: 999px;
      cursor: pointer;
      font-family: var(--sans);
      font-size: 13px;
      font-weight: 400;
      white-space: nowrap;
      transition: color 0.2s var(--ease), background 0.2s var(--ease), border-color 0.2s var(--ease), transform 0.15s var(--ease);
    }
    nav button:hover { color: var(--text); background: var(--surface-2); }
    nav button.active {
      background: var(--inv-bg);
      color: var(--inv-text);
      font-weight: 500;
    }
    main {
      max-width: 1240px;
      margin: 0 auto;
      padding: 24px 20px 64px;
    }
    .section-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      margin: 24px 0 12px;
    }
    .section-title {
      margin: 0;
      font-size: 13px;
      font-weight: 500;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text-secondary);
    }
    .section-meta {
      font-family: var(--mono);
      font-size: 11px;
      color: var(--text-muted);
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 10px;
      margin-bottom: 16px;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      transition: border-color 0.25s var(--ease), transform 0.25s var(--ease), background 0.25s var(--ease);
      animation: fadeUp 0.35s var(--ease) both;
    }
    .card:hover { border-color: var(--border-strong); background: var(--surface-2); }
    .metric-val {
      font-size: 26px;
      font-weight: 400;
      letter-spacing: -0.03em;
      font-variant-numeric: tabular-nums;
      color: var(--text);
      line-height: 1.15;
    }
    .metric-lbl {
      margin-top: 6px;
      font-size: 12px;
      font-weight: 400;
      color: var(--text-muted);
    }
    .skills-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .pill {
      display: inline-flex;
      align-items: center;
      padding: 3px 10px;
      border-radius: 999px;
      font-family: var(--mono);
      font-size: 11px;
      font-weight: 400;
      color: var(--text);
      background: var(--surface-2);
      border: 1px solid var(--border);
    }
    .pipeline {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 10px;
    }
    .stage-col {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px;
      min-height: 180px;
    }
    .stage-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding-bottom: 10px;
      margin-bottom: 10px;
      border-bottom: 1px solid var(--border);
      font-size: 12px;
      font-weight: 500;
      color: var(--text-secondary);
      letter-spacing: 0.02em;
    }
    .stage-count {
      font-family: var(--mono);
      font-size: 11px;
      color: var(--text-muted);
    }
    .app-item {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 10px;
      margin-bottom: 8px;
      transition: border-color 0.2s var(--ease);
    }
    .app-item:hover { border-color: var(--border-strong); }
    .app-title { font-size: 13px; font-weight: 500; color: var(--text); }
    .app-sub { font-size: 12px; color: var(--text-muted); margin-top: 2px; }
    .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; }
    input, select, textarea {
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 9px;
      padding: 9px 12px;
      font-family: var(--sans);
      font-size: 13px;
      font-weight: 400;
      outline: none;
      transition: border-color 0.2s var(--ease);
    }
    input:focus, select:focus, textarea:focus { border-color: var(--text); }
    input[type="text"], textarea { flex: 1; min-width: 200px; }
    .btn {
      background: var(--inv-bg);
      color: var(--inv-text);
      border: 1px solid var(--inv-bg);
      border-radius: 9px;
      padding: 9px 16px;
      font-family: var(--sans);
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
      transition: opacity 0.2s var(--ease), transform 0.15s var(--ease);
      white-space: nowrap;
    }
    .btn:hover { opacity: 0.88; }
    .btn:active { transform: scale(0.98); }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-ghost {
      background: transparent;
      color: var(--text);
      border: 1px solid var(--border);
    }
    .btn-ghost:hover { background: var(--surface-2); border-color: var(--border-strong); opacity: 1; }
    .btn-sm { padding: 6px 11px; font-size: 12px; }
    .hidden { display: none !important; }
    .chat-shell {
      display: flex;
      flex-direction: column;
      height: calc(100vh - 170px);
      min-height: 420px;
      max-height: 680px;
    }
    .chat-box {
      flex: 1;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
      padding: 4px 2px 16px;
    }
    .msg {
      padding: 11px 14px;
      border-radius: 12px;
      max-width: 78%;
      white-space: pre-wrap;
      font-size: 13.5px;
      line-height: 1.55;
      animation: fadeUp 0.25s var(--ease) both;
    }
    .msg.user {
      align-self: flex-end;
      background: var(--inv-bg);
      color: var(--inv-text);
    }
    .msg.assistant {
      align-self: flex-start;
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
    }
    .thinking {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 10px 14px;
      border-radius: 12px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--text-secondary);
      font-size: 13px;
      align-self: flex-start;
      animation: fadeUp 0.2s var(--ease) both;
    }
    .dots { display: inline-flex; gap: 4px; }
    .dots span {
      width: 5px;
      height: 5px;
      border-radius: 50%;
      background: var(--text);
      animation: pulseDot 1.2s infinite ease-in-out;
    }
    .dots span:nth-child(2) { animation-delay: 0.2s; }
    .dots span:nth-child(3) { animation-delay: 0.4s; }
    .shimmer {
      height: 68px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: linear-gradient(90deg, var(--surface) 25%, #18181b 50%, var(--surface) 75%);
      background-size: 200% 100%;
      animation: shimmer 1.4s infinite linear;
    }
    .empty-state {
      text-align: center;
      padding: 36px 16px;
      color: var(--text-muted);
      font-size: 13px;
      border: 1px dashed var(--border);
      border-radius: 12px;
    }
    .error-banner {
      padding: 10px 14px;
      border: 1px solid rgba(255, 255, 255, 0.25);
      background: #18181b;
      border-radius: 10px;
      margin-bottom: 14px;
      font-size: 13px;
      color: var(--text);
    }
    @keyframes fadeUp {
      from { opacity: 0; transform: translateY(6px); }
      to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulseDot {
      0%, 80%, 100% { opacity: 0.22; transform: scale(0.85); }
      40% { opacity: 1; transform: scale(1); }
    }
    @keyframes shimmer {
      0% { background-position: 200% 0; }
      100% { background-position: -200% 0; }
    }
    @media (max-width: 720px) {
      .header-inner { flex-direction: column; align-items: stretch; padding: 10px 14px; gap: 10px; }
      main { padding: 14px 14px 48px; }
      .grid { grid-template-columns: repeat(2, 1fr); }
      .pipeline { grid-template-columns: 1fr; }
      .msg { max-width: 92%; }
      .chat-shell { height: calc(100vh - 210px); }
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div class="brand">
        <span class="brand-dot"></span>
        <span>JobKingoAI</span>
        <span class="brand-sub">Workspace</span>
      </div>
      <nav id="tabs">
        <button class="active" onclick="showTab('overview', this)">Overview</button>
        <button onclick="showTab('jobs', this)">Jobs</button>
        <button onclick="showTab('chat', this)">AI Chat</button>
        <button onclick="showTab('interview', this)">Interview</button>
        <button onclick="showTab('followups', this)">Follow-Ups</button>
      </nav>
    </div>
  </header>

  <main>
    <div id="err-banner" class="error-banner hidden"></div>

    <section id="tab-overview">
      <div class="grid" id="metrics">
        <div class="shimmer"></div><div class="shimmer"></div><div class="shimmer"></div><div class="shimmer"></div>
      </div>
      <div class="card">
        <div class="skills-bar">
          <span class="section-meta" style="text-transform:uppercase;letter-spacing:0.08em;">Top Matched Skills</span>
          <span id="top-skills" class="section-meta">Syncing...</span>
        </div>
      </div>
      <div class="section-head">
        <h3 class="section-title">Application Pipeline</h3>
        <span class="section-meta" id="pipeline-meta"></span>
      </div>
      <div class="pipeline" id="pipeline"></div>
    </section>

    <section id="tab-jobs" class="hidden">
      <div class="row">
        <input id="search-q" type="text" placeholder="Search live roles (e.g. python, fastapi, fullstack)..." onkeydown="if(event.key==='Enter')searchJobs()" />
        <button id="search-btn" class="btn" onclick="searchJobs()">Search Live</button>
      </div>
      <div id="search-thinking" class="thinking hidden" style="margin-bottom:12px;">
        <div class="dots"><span></span><span></span><span></span></div>
        <span>Scanning live job boards and scoring match fit...</span>
      </div>
      <div id="jobs-list"></div>
    </section>

    <section id="tab-chat" class="hidden">
      <div class="card chat-shell">
        <div class="chat-box" id="chat-box"></div>
        <div id="chat-thinking" class="thinking hidden" style="margin-bottom:10px;">
          <div class="dots"><span></span><span></span><span></span></div>
          <span>Thinking through your profile, jobs, and history...</span>
        </div>
        <div class="row" style="margin-bottom:0;">
          <input id="chat-in" type="text" placeholder="Ask anything about jobs, resume tailoring, profile updates, or interviews..." onkeydown="if(event.key==='Enter')sendChat()" />
          <button id="chat-btn" class="btn" onclick="sendChat()">Send</button>
        </div>
      </div>
    </section>

    <section id="tab-interview" class="hidden">
      <div class="row">
        <select id="prep-job-select" style="flex:1;min-width:220px;"></select>
        <button id="prep-btn" class="btn" onclick="runInterviewPrep()">Generate Prep Kit</button>
      </div>
      <div id="prep-thinking" class="thinking hidden" style="margin-bottom:12px;">
        <div class="dots"><span></span><span></span><span></span></div>
        <span>Synthesizing role-specific technical, STAR, and architecture prompts...</span>
      </div>
      <div id="prep-out" class="card">
        <div class="empty-state">Select a role above to generate a tailored interview preparation kit.</div>
      </div>
    </section>

    <section id="tab-followups" class="hidden">
      <div class="section-head" style="margin-top:0;">
        <h3 class="section-title">Follow-Up Queue</h3>
        <span class="section-meta">Zero-placeholder verified drafts</span>
      </div>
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

    function esc(str) {
      return String(str || '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
    }

    async function api(url, opts) {
      const r = await fetch(url, opts);
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return await r.json();
    }

    async function loadAll() {
      const banner = document.getElementById('err-banner');
      try {
        banner.classList.add('hidden');
        const [analytics, apps, jobs, hist, fups] = await Promise.all([
          api('/api/analytics'),
          api('/api/applications'),
          api('/api/jobs'),
          api('/api/chat/history'),
          api('/api/followups'),
        ]);

        document.getElementById('metrics').innerHTML = [
          ['Cached Jobs', analytics.total_jobs],
          ['High Match 70%+', analytics.high_match],
          ['Applications', analytics.total_apps],
          ['Interviews', analytics.interviews],
          ['Response Rate', analytics.response_rate_pct + '%'],
          ['Avg Match', analytics.avg_applied_match_score + '%'],
        ].map(([l, v], idx) =>
          `<div class="card" style="animation-delay:${idx * 35}ms"><div class="metric-val">${v}</div><div class="metric-lbl">${l}</div></div>`
        ).join('');

        document.getElementById('top-skills').innerHTML =
          (analytics.top_matched_skills || []).map(s => `<span class="pill">${esc(s)}</span>`).join('') || 'No matched skills yet';

        document.getElementById('pipeline-meta').textContent = apps.length + ' total tracked';
        const stages = ['Saved', 'Dry-Run', 'Emailed', 'Applied', 'Interview', 'Offer'];
        document.getElementById('pipeline').innerHTML = stages.map(st => {
          const items = apps.filter(a => a.status === st);
          return `<div class="stage-col"><div class="stage-head"><span>${st}</span><span class="stage-count">${items.length}</span></div>` +
            (items.length ? items.map(a => `
              <div class="app-item">
                <div class="app-title">${esc(a.job_title)}</div>
                <div class="app-sub">${esc(a.company)} · ${a.match_score}%</div>
                <select onchange="updateStage(${a.id}, this.value)" style="margin-top:8px;width:100%;font-size:12px;padding:6px 8px;">
                  ${stages.concat(['Rejected']).map(opt => `<option value="${opt}" ${opt===a.status?'selected':''}>${opt}</option>`).join('')}
                </select>
              </div>`).join('') : '<div style="font-size:12px;color:var(--text-muted);padding:8px 0;">Empty</div>') + `</div>`;
        }).join('');

        document.getElementById('jobs-list').innerHTML = jobs.slice(0, 30).map((j, i) => `
          <div class="card" style="margin-bottom:10px;animation-delay:${Math.min(i, 8) * 25}ms">
            <div class="row" style="justify-content:space-between;margin-bottom:6px;">
              <span style="font-weight:500;font-size:14px;">#${i+1} ${esc(j.title)} · ${esc(j.company)}</span>
              <span class="pill">${j.match_score}% match</span>
            </div>
            <div class="section-meta">${esc(j.location)} · ${esc(j.apply_email || 'Web URL')} · Exp: ${esc(j.experience_fit || 'N/A')} · Salary: ${esc(j.salary_fit || 'N/A')}</div>
            <div style="margin-top:8px;display:flex;flex-wrap:wrap;gap:6px;">
              ${(j.matched_skills||[]).map(s => `<span class="pill">${esc(s)}</span>`).join('') || '<span class="section-meta">No direct skill tags</span>'}
            </div>
          </div>`).join('') || '<div class="empty-state">No cached jobs yet. Search above or run /for-me in CLI.</div>';

        document.getElementById('prep-job-select').innerHTML = jobs.length
          ? jobs.slice(0, 25).map((j, i) => `<option value="${i+1}">#${i+1} ${esc(j.title)} · ${esc(j.company)}</option>`).join('')
          : '<option value="1">No jobs loaded yet</option>';

        const box = document.getElementById('chat-box');
        box.innerHTML = hist.length
          ? hist.map(m => `<div class="msg ${m.role}">${esc(m.content)}</div>`).join('')
          : '<div class="empty-state">Start a conversation below. Your messages and AI replies persist in SQLite.</div>';
        box.scrollTop = box.scrollHeight;

        document.getElementById('followups-list').innerHTML = fups.length
          ? fups.map(a => `
            <div class="card" style="margin-bottom:10px;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;">
              <div>
                <div class="app-title">${esc(a.job_title)} · ${esc(a.company)}</div>
                <div class="app-sub">${esc(a.apply_email)} · ${esc(a.status)}</div>
              </div>
              <button class="btn btn-ghost btn-sm" onclick="sendFollowup(${a.id}, this)">Send Follow-Up</button>
            </div>`).join('')
          : '<div class="empty-state">No emailed applications ready for follow-up yet.</div>';
      } catch (err) {
        banner.textContent = 'Connection error while syncing workspace: ' + err.message;
        banner.classList.remove('hidden');
      }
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
      const btn = document.getElementById('search-btn');
      const think = document.getElementById('search-thinking');
      btn.disabled = true;
      think.classList.remove('hidden');
      try {
        await api('/api/search', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({query: q})
        });
        await loadAll();
      } finally {
        btn.disabled = false;
        think.classList.add('hidden');
      }
    }

    async function sendChat() {
      const inp = document.getElementById('chat-in');
      const btn = document.getElementById('chat-btn');
      const think = document.getElementById('chat-thinking');
      const msg = inp.value.trim();
      if (!msg) return;
      inp.value = '';
      btn.disabled = true;
      think.classList.remove('hidden');
      const box = document.getElementById('chat-box');
      box.insertAdjacentHTML('beforeend', `<div class="msg user">${esc(msg)}</div>`);
      box.scrollTop = box.scrollHeight;
      try {
        await api('/api/chat', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({message: msg})
        });
        await loadAll();
      } finally {
        btn.disabled = false;
        think.classList.add('hidden');
      }
    }

    async function runInterviewPrep() {
      const idx = parseInt(document.getElementById('prep-job-select').value || '1', 10);
      const btn = document.getElementById('prep-btn');
      const think = document.getElementById('prep-thinking');
      btn.disabled = true;
      think.classList.remove('hidden');
      try {
        const data = await api('/api/interview', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({job_index: idx})
        });
        if (data.error) {
          document.getElementById('prep-out').innerHTML = `<div class="empty-state">${esc(data.error)}</div>`;
          return;
        }
        document.getElementById('prep-out').innerHTML = `
          <div class="section-title" style="margin-bottom:6px;">30-Second Pitch</div>
          <p style="margin-top:0;color:var(--text);">${esc(data.pitch || '')}</p>
          <div class="section-title" style="margin:14px 0 6px;">Technical Questions</div>
          <ul style="padding-left:18px;margin:0;">${(data.technical_questions||[]).map(q=>`<li style="margin-bottom:6px;">${esc(q)}</li>`).join('')}</ul>
          <div class="section-title" style="margin:14px 0 6px;">Behavioral Questions (STAR)</div>
          <ul style="padding-left:18px;margin:0;">${(data.behavioral_questions||[]).map(q=>`<li style="margin-bottom:6px;">${esc(q)}</li>`).join('')}</ul>
          <div class="section-title" style="margin:14px 0 6px;">System Design</div>
          <p style="margin:0;color:var(--text);">${esc(data.system_design_prompt || '')}</p>`;
      } finally {
        btn.disabled = false;
        think.classList.add('hidden');
      }
    }

    async function sendFollowup(appId, btn) {
      if (btn) btn.disabled = true;
      try {
        const res = await api('/api/followups/send', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({app_id: appId})
        });
        alert(res.message || 'Done');
        await loadAll();
      } finally {
        if (btn) btn.disabled = false;
      }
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
