"""Cross-platform responsive Web Dashboard & REST API for JobKingoAI (desktop, mobile, tablet)."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, unquote, urlparse

from jobkingoai import __app_name__, __version__
from jobkingoai.chat import route_chat_message
from jobkingoai.config import AppConfig, PROVIDER_DEFAULTS, get_outbox_dir, get_resumes_dir, mask_secret
from jobkingoai.database import JobDatabase
from jobkingoai.emailer import build_gmail_compose_url, build_mailto_url, send_application_email, test_smtp_connection
from jobkingoai.followup import draft_followup_email, send_followup_email
from jobkingoai.interview import generate_interview_prep
from jobkingoai.job_fetcher import fetch_jobs_for_profile, fetch_latest_jobs
from jobkingoai.llm import LLMClient
from jobkingoai.logging_config import get_logger
from jobkingoai.matcher import apply_fast_match, compute_ai_match, compute_fast_match
from jobkingoai.models import ApplicationRecord, CandidateProfile, JobListing
from jobkingoai.resume_gen import (
    export_markdown_to_pdf,
    generate_cover_letter,
    generate_tailored_resume_markdown,
    parse_resume_to_profile,
    sanitize_human_text,
    save_resume_bundle,
)
from jobkingoai.validator import find_placeholders, validate_application

logger = get_logger("jobkingoai.web")


def _run_coro(coro: Any) -> Any:
    """Run an async coroutine safely from sync handlers, even if a loop is active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
  <title>JobKingoAI — Career Command Center</title>
  <style>
    :root {
      --bg: #080a10;
      --surface: #0f131d;
      --surface-2: #161b28;
      --surface-3: #1e2536;
      --border: rgba(148, 163, 184, 0.14);
      --border-strong: rgba(148, 163, 184, 0.28);
      --text: #f8fafc;
      --text-secondary: #94a3b8;
      --text-muted: #64748b;
      --accent: #f97316;
      --accent-hover: #fb923c;
      --accent-soft: rgba(249, 115, 22, 0.14);
      --royal: #6366f1;
      --royal-soft: rgba(99, 102, 241, 0.14);
      --good: #10b981;
      --good-soft: rgba(16, 185, 129, 0.14);
      --warn: #f59e0b;
      --ease: cubic-bezier(0.16, 1, 0.3, 1);
      --mono: "SF Mono", "JetBrains Mono", ui-monospace, Menlo, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", sans-serif;
      --shadow: 0 8px 30px rgba(0, 0, 0, 0.35);
    }
    [data-theme="light"] {
      --bg: #f6f7fb;
      --surface: #ffffff;
      --surface-2: #f1f5f9;
      --surface-3: #e2e8f0;
      --border: rgba(15, 23, 42, 0.10);
      --border-strong: rgba(15, 23, 42, 0.22);
      --text: #0f172a;
      --text-secondary: #475569;
      --text-muted: #64748b;
      --accent: #ea580c;
      --accent-hover: #f97316;
      --accent-soft: rgba(234, 88, 12, 0.10);
      --royal: #4f46e5;
      --royal-soft: rgba(79, 70, 229, 0.10);
      --good: #059669;
      --good-soft: rgba(5, 150, 105, 0.10);
      --warn: #d97706;
      --shadow: 0 4px 20px rgba(15, 23, 42, 0.06);
    }
    * { box-sizing: border-box; -webkit-font-smoothing: antialiased; }
    html, body {
      margin: 0; padding: 0; background: var(--bg); color: var(--text);
      font-family: var(--sans); font-weight: 400; font-size: 13.5px; line-height: 1.55;
      transition: background 0.25s var(--ease), color 0.25s var(--ease);
    }
    .app-shell { display: flex; min-height: 100vh; }

    /* Sidebar */
    .sidebar {
      width: 248px; flex-shrink: 0; background: var(--surface);
      border-right: 1px solid var(--border);
      display: flex; flex-direction: column; justify-content: space-between;
      position: sticky; top: 0; height: 100vh; padding: 18px 14px; z-index: 40;
      transition: transform 0.25s var(--ease), background 0.25s var(--ease);
    }
    .brand {
      display: flex; align-items: center; justify-content: space-between;
      padding: 4px 8px 16px; border-bottom: 1px solid var(--border); margin-bottom: 14px;
    }
    .brand-left { display: flex; align-items: center; gap: 10px; font-size: 15.5px; font-weight: 500; letter-spacing: -0.02em; }
    .brand-mark {
      width: 24px; height: 24px; border-radius: 7px;
      background: linear-gradient(135deg, var(--royal), var(--accent));
      display: flex; align-items: center; justify-content: center;
      color: #fff; font-size: 12px; font-weight: 500;
    }
    .nav-list { display: flex; flex-direction: column; gap: 4px; }
    .nav-btn {
      display: flex; align-items: center; justify-content: space-between; width: 100%;
      background: transparent; color: var(--text-secondary); border: 1px solid transparent;
      border-radius: 9px; padding: 9px 12px; cursor: pointer; font-family: var(--sans); font-size: 13px; font-weight: 400;
      transition: all 0.18s var(--ease); text-align: left;
    }
    .nav-btn:hover { color: var(--text); background: var(--surface-2); }
    .nav-btn.active {
      background: var(--accent-soft); color: var(--accent);
      border-color: rgba(249, 115, 22, 0.28); font-weight: 500;
    }
    .nav-badge { font-family: var(--mono); font-size: 11px; opacity: 0.8; }
    .sidebar-footer { border-top: 1px solid var(--border); padding-top: 14px; display: flex; flex-direction: column; gap: 10px; }
    .mini-meter { background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
    .meter-bar { height: 5px; background: var(--surface-3); border-radius: 999px; overflow: hidden; margin-top: 7px; }
    .meter-fill { height: 100%; background: linear-gradient(90deg, var(--royal), var(--accent)); width: 0%; transition: width 0.5s var(--ease); }

    /* Workspace & Topbar */
    .workspace { flex: 1; min-width: 0; display: flex; flex-direction: column; }
    .topbar {
      position: sticky; top: 0; z-index: 25;
      background: color-mix(in srgb, var(--surface) 86%, transparent);
      backdrop-filter: blur(14px); border-bottom: 1px solid var(--border);
      padding: 11px 24px; display: flex; align-items: center; justify-content: space-between; gap: 12px;
    }
    .topbar-left, .topbar-right { display: flex; align-items: center; gap: 10px; }
    .menu-toggle {
      display: none; background: var(--surface-2); color: var(--text);
      border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; cursor: pointer;
    }
    .page-title { font-size: 15px; font-weight: 500; letter-spacing: -0.02em; }
    .status-pill {
      font-family: var(--mono); font-size: 11px; color: var(--text-secondary);
      padding: 4px 10px; border: 1px solid var(--border); background: var(--surface-2); border-radius: 999px;
    }
    main { max-width: 1380px; width: 100%; margin: 0 auto; padding: 20px 24px 64px; }

    /* Cards & Grids */
    .grid-metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin-bottom: 16px; }
    .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; margin-bottom: 16px; }
    .card {
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
      box-shadow: var(--shadow); transition: border-color 0.2s var(--ease), transform 0.2s var(--ease);
      animation: fadeUp 0.28s var(--ease) both;
    }
    .card:hover { border-color: var(--border-strong); }
    .metric-val { font-size: 26px; font-weight: 400; letter-spacing: -0.03em; font-variant-numeric: tabular-nums; line-height: 1.15; }
    .metric-lbl { margin-top: 5px; font-size: 12px; color: var(--text-muted); }
    .section-head { display: flex; align-items: center; justify-content: space-between; margin: 20px 0 12px; }
    .section-title { margin: 0; font-size: 11.5px; font-weight: 500; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-secondary); }
    .section-meta { font-family: var(--mono); font-size: 11px; color: var(--text-muted); }

    /* Guide Box */
    .guide-box {
      background: linear-gradient(135deg, var(--royal-soft), var(--accent-soft));
      border: 1px solid var(--border-strong); border-radius: 12px; padding: 14px 16px; margin-bottom: 16px;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    }

    /* Pills & Sentiment */
    .pill {
      display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px; border-radius: 999px;
      font-family: var(--mono); font-size: 11px; font-weight: 400; color: var(--text-secondary);
      background: var(--surface-2); border: 1px solid var(--border);
    }
    .pill-good { background: var(--good-soft); color: var(--good); border-color: rgba(16, 185, 129, 0.28); }
    .pill-accent { background: var(--accent-soft); color: var(--accent); border-color: rgba(249, 115, 22, 0.28); }
    .pill-royal { background: var(--royal-soft); color: var(--royal); border-color: rgba(99, 102, 241, 0.28); }
    .sentiment-bar { height: 4px; width: 56px; background: var(--surface-3); border-radius: 999px; overflow: hidden; display: inline-block; vertical-align: middle; margin-left: 4px; }
    .sentiment-fill { height: 100%; background: linear-gradient(90deg, var(--royal), var(--accent)); }

    /* Split-Pane Jobs Workspace */
    .jobs-split { display: grid; grid-template-columns: 1.15fr 0.95fr; gap: 16px; align-items: start; }
    .job-card {
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px;
      margin-bottom: 10px; cursor: pointer; transition: all 0.18s var(--ease);
    }
    .job-card:hover { border-color: var(--border-strong); background: var(--surface-2); }
    .job-card.selected { border-color: var(--accent); background: var(--surface-2); box-shadow: 0 0 0 1px var(--accent); }
    .detail-pane {
      position: sticky; top: 72px; background: var(--surface); border: 1px solid var(--border);
      border-radius: 14px; padding: 18px; box-shadow: var(--shadow); max-height: calc(100vh - 96px); overflow-y: auto;
    }
    .pane-tabs { display: flex; gap: 6px; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 14px; }
    .pane-tab {
      background: transparent; color: var(--text-secondary); border: 1px solid transparent;
      border-radius: 8px; padding: 6px 12px; font-size: 12.5px; cursor: pointer;
    }
    .pane-tab.active { background: var(--accent-soft); color: var(--accent); border-color: rgba(249,115,22,0.3); font-weight: 500; }

    /* Pipeline */
    .pipeline { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; }
    .stage-col { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 12px; min-height: 170px; }
    .stage-head { display: flex; justify-content: space-between; align-items: center; padding-bottom: 9px; margin-bottom: 9px; border-bottom: 1px solid var(--border); font-size: 12px; font-weight: 500; color: var(--text-secondary); }
    .app-item { background: var(--surface-2); border: 1px solid var(--border); border-radius: 9px; padding: 9px; margin-bottom: 8px; }
    .app-title { font-size: 13px; font-weight: 500; color: var(--text); }
    .app-sub { font-size: 11.5px; color: var(--text-muted); margin-top: 2px; }

    /* Controls & Inputs */
    .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }
    .field { display: flex; flex-direction: column; gap: 5px; margin-bottom: 11px; }
    .field label { font-size: 12px; color: var(--text-secondary); }
    input, select, textarea {
      background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 8px;
      padding: 8px 11px; font-family: var(--sans); font-size: 13px; font-weight: 400; outline: none; width: 100%;
      transition: border-color 0.2s var(--ease);
    }
    input[type="checkbox"] { width: auto; accent-color: var(--accent); cursor: pointer; }
    input:focus, select:focus, textarea:focus { border-color: var(--accent); }
    .row input[type="text"] { flex: 1; min-width: 180px; width: auto; }
    .btn {
      background: var(--accent); color: #ffffff; border: 1px solid var(--accent);
      border-radius: 8px; padding: 8px 14px; font-family: var(--sans); font-size: 12.5px; font-weight: 500;
      cursor: pointer; transition: all 0.18s var(--ease); white-space: nowrap; text-decoration: none;
      display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    }
    .btn:hover { background: var(--accent-hover); border-color: var(--accent-hover); }
    .btn:active { transform: scale(0.98); }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-royal { background: var(--royal); border-color: var(--royal); color: #fff; }
    .btn-ghost { background: var(--surface-2); color: var(--text); border: 1px solid var(--border); }
    .btn-ghost:hover { border-color: var(--border-strong); background: var(--surface-3); }
    .btn-sm { padding: 5px 10px; font-size: 12px; }
    .chip {
      background: var(--surface-2); color: var(--text-secondary); border: 1px solid var(--border);
      border-radius: 999px; padding: 4px 11px; font-size: 11.5px; cursor: pointer; transition: all 0.18s var(--ease);
    }
    .chip:hover { color: var(--accent); border-color: var(--accent); }

    .pagination { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border); }

    /* Chat */
    .chat-shell { display: flex; flex-direction: column; height: calc(100vh - 108px); min-height: 460px; background: var(--surface); border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }
    .chat-box { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 14px; padding: 20px 24px; }
    .msg-wrap { display: flex; flex-direction: column; gap: 4px; max-width: 74%; animation: fadeUp 0.22s var(--ease) both; }
    .msg-wrap.user { align-self: flex-end; align-items: flex-end; }
    .msg-wrap.assistant { align-self: flex-start; align-items: flex-start; }
    .msg-role { font-family: var(--mono); font-size: 10.5px; color: var(--text-muted); padding: 0 4px; }
    .msg { padding: 11px 15px; border-radius: 13px; white-space: pre-wrap; font-size: 13.5px; line-height: 1.58; }
    .msg.user { background: var(--accent); color: #ffffff; border-bottom-right-radius: 4px; }
    .msg.assistant { background: var(--surface-2); color: var(--text); border: 1px solid var(--border); border-bottom-left-radius: 4px; }
    .chat-dock { border-top: 1px solid var(--border); background: var(--surface); padding: 12px 18px 14px; }

    .thinking { display: inline-flex; align-items: center; gap: 8px; padding: 9px 13px; border-radius: 10px; background: var(--surface-2); border: 1px solid var(--border); color: var(--text-secondary); font-size: 12.5px; align-self: flex-start; }
    .dots { display: inline-flex; gap: 4px; }
    .dots span { width: 5px; height: 5px; border-radius: 50%; background: var(--accent); animation: pulseDot 1.2s infinite ease-in-out; }
    .dots span:nth-child(2) { animation-delay: 0.2s; }
    .dots span:nth-child(3) { animation-delay: 0.4s; }
    .shimmer { height: 74px; border-radius: 12px; border: 1px solid var(--border); background: linear-gradient(90deg, var(--surface) 25%, var(--surface-2) 50%, var(--surface) 75%); background-size: 200% 100%; animation: shimmer 1.4s infinite linear; }
    .empty-state { text-align: center; padding: 30px 16px; color: var(--text-muted); font-size: 13px; border: 1px dashed var(--border); border-radius: 12px; }
    .banner { padding: 10px 14px; border: 1px solid var(--accent); background: var(--accent-soft); border-radius: 10px; margin-bottom: 14px; font-size: 13px; color: var(--text); }
    .hidden { display: none !important; }

    .modal-backdrop { position: fixed; inset: 0; z-index: 60; background: rgba(0,0,0,0.72); backdrop-filter: blur(8px); display: flex; align-items: center; justify-content: center; padding: 16px; }
    .modal { width: 100%; max-width: 780px; max-height: 90vh; overflow-y: auto; background: var(--surface); border: 1px solid var(--border-strong); border-radius: 14px; padding: 20px; box-shadow: var(--shadow); animation: fadeUp 0.22s var(--ease) both; }

    @keyframes fadeUp { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
    @keyframes pulseDot { 0%, 80%, 100% { opacity: 0.22; transform: scale(0.85); } 40% { opacity: 1; transform: scale(1); } }
    @keyframes shimmer { 0% { background-position: 200% 0; } 100% { background-position: -200% 0; } }

    @media (max-width: 1024px) {
      .jobs-split { grid-template-columns: 1fr; }
      .detail-pane { position: static; max-height: none; }
    }
    @media (max-width: 820px) {
      .sidebar { position: fixed; left: 0; top: 0; bottom: 0; transform: translateX(-100%); }
      .sidebar.open { transform: translateX(0); box-shadow: 0 0 40px rgba(0,0,0,0.6); }
      .menu-toggle { display: inline-flex; }
      .topbar { padding: 10px 14px; }
      main { padding: 14px 14px 56px; }
      .grid-metrics { grid-template-columns: repeat(2, 1fr); }
      .pipeline { grid-template-columns: 1fr; }
      .msg-wrap { max-width: 92%; }
      .chat-shell { height: calc(100vh - 88px); }
    }
  </style>
</head>
<body>
  <div class="app-shell">
    <aside class="sidebar" id="sidebar">
      <div>
        <div class="brand">
          <div class="brand-left"><span class="brand-mark">JK</span><span>JobKingoAI</span></div>
          <span class="section-meta">v0.1</span>
        </div>
        <div class="nav-list" id="tabs">
          <button class="nav-btn active" onclick="showTab('overview', 'Overview & Analytics', this)">
            <span>Overview</span><span class="nav-badge" id="nav-b-overview">●</span>
          </button>
          <button class="nav-btn" onclick="showTab('jobs', 'Jobs & Apply Workspace', this)">
            <span>Jobs & Apply</span><span class="nav-badge" id="nav-b-jobs">0</span>
          </button>
          <button class="nav-btn" onclick="showTab('chat', 'AI Assistant', this)">
            <span>AI Chat</span><span class="nav-badge" id="nav-b-chat">0</span>
          </button>
          <button class="nav-btn" onclick="showTab('resumes', 'ATS Resumes', this)">
            <span>Resumes</span><span class="nav-badge" id="nav-b-resumes">0</span>
          </button>
          <button class="nav-btn" onclick="showTab('interview', 'Interview Prep', this)">
            <span>Interview</span><span class="nav-badge">AI</span>
          </button>
          <button class="nav-btn" onclick="showTab('followups', 'Follow-Up Queue', this)">
            <span>Follow-Ups</span><span class="nav-badge" id="nav-b-fups">0</span>
          </button>
          <button class="nav-btn" onclick="showTab('sent', 'Sent Mails & Outbox', this)">
            <span>Sent Mails</span><span class="nav-badge" id="nav-b-sent">0</span>
          </button>
          <button class="nav-btn" onclick="showTab('settings', 'Settings & Profile', this)">
            <span>Settings</span><span class="nav-badge">⚙</span>
          </button>
        </div>
      </div>

      <div class="sidebar-footer">
        <div class="mini-meter">
          <div class="row" style="justify-content:space-between;margin-bottom:0;">
            <span class="section-meta">Profile Readiness</span>
            <span class="section-meta" id="side-prof-pct">0%</span>
          </div>
          <div class="meter-bar"><div class="meter-fill" id="side-prof-bar"></div></div>
        </div>
        <button class="btn btn-sm" style="width:100%;" onclick="generateGeneralResume()">+ Generate Resume PDF</button>
      </div>
    </aside>

    <div class="workspace">
      <div class="topbar">
        <div class="topbar-left">
          <button class="menu-toggle" onclick="toggleSidebar()">Menu</button>
          <span class="page-title" id="topbar-title">Overview & Analytics</span>
        </div>
        <div class="topbar-right">
          <span class="status-pill" id="hdr-status">Syncing...</span>
          <button class="btn btn-ghost btn-sm" id="theme-btn" onclick="toggleTheme()">Light Mode</button>
        </div>
      </div>

      <main>
        <div id="status-banner" class="banner hidden"></div>

        <section id="tab-overview">
          <div class="card" style="margin-bottom:16px;" id="guided-card">
            <div class="row" style="justify-content:space-between;margin-bottom:10px;">
              <span class="section-title">Guided Hiring Pipeline (5 Steps to Offer)</span>
              <span class="pill pill-accent" id="guided-pct">0/5 Complete</span>
            </div>
            <div id="guided-steps" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;"></div>
          </div>

          <div class="grid-metrics" id="metrics">
            <div class="shimmer"></div><div class="shimmer"></div><div class="shimmer"></div><div class="shimmer"></div>
          </div>

          <div class="two-col">
            <div class="card">
              <div class="row" style="justify-content:space-between;margin-bottom:10px;">
                <span class="section-title">Application Funnel</span>
                <span class="section-meta" id="funnel-meta"></span>
              </div>
              <div id="chart-funnel"></div>
            </div>
            <div class="card">
              <div class="row" style="justify-content:space-between;margin-bottom:10px;">
                <span class="section-title">Match Score Distribution</span>
                <span class="section-meta">All cached jobs</span>
              </div>
              <div id="chart-dist"></div>
            </div>
          </div>

          <div class="two-col">
            <div class="card">
              <div class="section-title" style="margin-bottom:10px;">Top Matched Skills</div>
              <div id="top-skills" style="display:flex;flex-wrap:wrap;gap:7px;"></div>
            </div>
            <div class="card">
              <div class="row" style="justify-content:space-between;margin-bottom:8px;">
                <span class="section-title">Profile Readiness</span>
                <span class="pill pill-accent" id="prof-score-pill">--%</span>
              </div>
              <div class="section-meta" id="prof-score-detail">Checking profile...</div>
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
            <input id="search-q" type="text" placeholder="Search live across 7 boards (e.g. python, react, ai)..." onkeydown="if(event.key==='Enter')searchJobs()" />
            <button id="search-btn" class="btn" onclick="searchJobs()">Search Live</button>
            <button id="forme-btn" class="btn btn-royal" onclick="searchForMe()">Find For Me</button>
          </div>

          <div class="row" style="margin-bottom:12px;">
            <select id="filter-remote" onchange="resetPageAndRender()" style="width:auto;min-width:130px;">
              <option value="all">All Work Modes</option>
              <option value="remote">Remote Only</option>
              <option value="onsite">Onsite / Hybrid</option>
            </select>
            <select id="filter-location" onchange="resetPageAndRender()" style="width:auto;min-width:150px;">
              <option value="">All Locations</option>
            </select>
            <select id="filter-score" onchange="resetPageAndRender()" style="width:auto;min-width:125px;">
              <option value="0">All Scores (0%+)</option>
              <option value="50">50%+ Match</option>
              <option value="70">70%+ Match</option>
            </select>
            <select id="filter-email" onchange="resetPageAndRender()" style="width:auto;min-width:140px;">
              <option value="all">All Contact Types</option>
              <option value="has_email">Has Email Only</option>
              <option value="no_email">No Email (Web Only)</option>
            </select>
            <select id="filter-sort" onchange="resetPageAndRender()" style="width:auto;min-width:135px;">
              <option value="score">Sort: Highest Match</option>
              <option value="company">Sort: Company A-Z</option>
              <option value="title">Sort: Role A-Z</option>
            </select>
            <input id="filter-text" type="text" placeholder="Filter title, company, skill..." oninput="resetPageAndRender()" style="min-width:160px;" />
          </div>

          <div class="card" style="padding:10px 14px;margin-bottom:14px;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;">
            <div class="row" style="margin-bottom:0;">
              <button class="btn btn-ghost btn-sm" onclick="selectPageJobs()">Select Page</button>
              <button class="btn btn-ghost btn-sm" onclick="selectTopJobs()">Select Top 70%+</button>
              <button class="btn btn-ghost btn-sm" onclick="clearSelection()">Clear</button>
              <button class="btn btn-ghost btn-sm" onclick="pruneNoEmailJobs()">Remove Non-Email Jobs</button>
              <span class="section-meta" id="bulk-count-meta">0 selected</span>
            </div>
            <button id="bulk-prep-btn" class="btn btn-sm" onclick="openBulkModal()">Bulk Prepare & Review</button>
          </div>

          <div id="search-thinking" class="thinking hidden" style="margin-bottom:12px;">
            <div class="dots"><span></span><span></span><span></span></div>
            <span>Scraping 7 job boards & extracting recruiter emails...</span>
          </div>

          <div class="jobs-split">
            <div>
              <div id="jobs-list"></div>
              <div class="pagination">
                <div class="row" style="margin-bottom:0;">
                  <span class="section-meta" id="jobs-count-meta">0 jobs</span>
                  <select id="page-size" onchange="resetPageAndRender()" style="width:auto;padding:5px 8px;font-size:12px;">
                    <option value="10">10 / page</option>
                    <option value="20" selected>20 / page</option>
                    <option value="50">50 / page</option>
                  </select>
                </div>
                <div class="row" style="margin-bottom:0;">
                  <button id="pg-prev" class="btn btn-ghost btn-sm" onclick="changePage(-1)">Prev</button>
                  <span class="section-meta" id="pg-info">Page 1 / 1</span>
                  <button id="pg-next" class="btn btn-ghost btn-sm" onclick="changePage(1)">Next</button>
                </div>
              </div>
            </div>

            <aside class="detail-pane" id="detail-pane">
              <div class="empty-state" id="pane-empty">Select any job on the left to inspect details, run AI Deep Match, tailor your PDF, or send an application email here.</div>
              <div id="pane-content" class="hidden">
                <div class="row" style="justify-content:space-between;margin-bottom:6px;">
                  <span style="font-weight:500;font-size:15px;" id="dp-title"></span>
                  <span class="pill pill-accent" id="dp-score"></span>
                </div>
                <div class="section-meta" id="dp-meta" style="margin-bottom:12px;"></div>
                <div class="pane-tabs">
                  <button class="pane-tab active" id="ptab-details" onclick="switchPaneTab('details')">Job Details</button>
                  <button class="pane-tab" id="ptab-apply" onclick="switchPaneTab('apply')">Prepare & Apply</button>
                </div>

                <div id="pane-details-body">
                  <div id="dp-evidence" style="margin-bottom:12px;"></div>
                  <div id="dp-ai-box" class="card hidden" style="margin-bottom:12px;background:var(--surface-2);"></div>
                  <div id="dp-desc" style="white-space:pre-wrap;font-size:13px;color:var(--text-secondary);max-height:320px;overflow-y:auto;border:1px solid var(--border);padding:12px;border-radius:9px;margin-bottom:14px;"></div>
                  <div class="row" style="margin-bottom:0;justify-content:flex-end;">
                    <button id="dp-ai-btn" class="btn btn-ghost btn-sm" onclick="runJobAIMatch()">AI Deep Match</button>
                    <a id="dp-url" class="btn btn-ghost btn-sm" href="#" target="_blank">Open URL</a>
                    <button class="btn btn-sm" onclick="switchPaneTab('apply')">Prepare & Apply →</button>
                  </div>
                </div>

                <div id="pane-apply-body" class="hidden">
                  <div id="dp-val" class="section-meta" style="margin-bottom:10px;"></div>
                  <div class="field"><label>Recipient Email (blank to save only)</label><input id="dp-to" type="text" /></div>
                  <div class="field"><label>Subject</label><input id="dp-subj" type="text" /></div>
                  <div class="row" style="margin-bottom:8px;">
                    <span class="section-meta">AI Tone:</span>
                    <button class="chip" onclick="quickRewrite('Make it concise under 110 words')">Concise</button>
                    <button class="chip" onclick="quickRewrite('Highlight technical architecture and impact')">Technical</button>
                    <button class="chip" onclick="quickRewrite('Direct startup founder-friendly tone')">Startup</button>
                  </div>
                  <div class="field"><label>Email Body (zero placeholders enforced)</label><textarea id="dp-body" rows="8"></textarea></div>
                  <div id="dp-pdf" class="section-meta" style="margin-bottom:10px;"></div>
                  <div class="row" style="margin-bottom:12px;">
                    <input id="dp-ai-instr" type="text" placeholder="Custom AI rewrite instruction..." />
                    <button id="dp-rewrite-btn" class="btn btn-ghost btn-sm" onclick="aiRewritePaneEmail()">AI Rewrite</button>
                  </div>
                  <div class="row" style="margin-bottom:0;justify-content:flex-end;">
                    <a id="dp-dl-pdf" class="btn btn-ghost btn-sm" href="#" target="_blank">Download PDF</a>
                    <button class="btn btn-ghost btn-sm" onclick="openMailtoApply('mailto')">Open Mail App</button>
                    <button class="btn btn-royal btn-sm" onclick="openMailtoApply('gmail')">Open in Gmail</button>
                    <button id="dp-send-btn" class="btn btn-sm" onclick="sendPaneApply()">Send via SMTP</button>
                  </div>
                </div>
              </div>
            </aside>
          </div>
        </section>

        <section id="tab-chat" class="hidden">
          <div class="chat-shell">
            <div class="chat-box" id="chat-box"></div>
            <div class="chat-dock">
              <div id="chat-thinking" class="thinking hidden" style="margin-bottom:10px;">
                <div class="dots"><span></span><span></span><span></span></div>
                <span>Thinking and executing request...</span>
              </div>
              <div class="row" style="margin-bottom:8px;">
                <button class="chip" onclick="sendChip('find jobs for me')">Find jobs for me</button>
                <button class="chip" onclick="sendChip('generate resume')">Generate resume</button>
                <button class="chip" onclick="sendChip('show analytics')">Show analytics</button>
                <button class="chip" onclick="sendChip('interview 1')">Interview prep #1</button>
              </div>
              <div class="row" style="margin-bottom:0;">
                <input id="chat-in" type="text" placeholder="Ask anything or run commands naturally..." onkeydown="if(event.key==='Enter')sendChat()" />
                <button id="chat-btn" class="btn" onclick="sendChat()">Send</button>
              </div>
            </div>
          </div>
        </section>

        <section id="tab-resumes" class="hidden">
          <div class="row" style="justify-content:space-between;">
            <div>
              <h3 class="section-title" style="margin:0;">ATS-Standard Resumes</h3>
              <span class="section-meta">Stored in project resumes/</span>
            </div>
            <button id="gen-res-btn" class="btn" onclick="generateGeneralResume()">Generate General Resume PDF</button>
          </div>
          <div id="resume-thinking" class="thinking hidden" style="margin-bottom:12px;">
            <div class="dots"><span></span><span></span><span></span></div>
            <span>Building ATS-standard PDF resume...</span>
          </div>
          <div id="resumes-list"></div>
        </section>

        <section id="tab-interview" class="hidden">
          <div class="row">
            <select id="prep-job-select" style="flex:1;min-width:220px;width:auto;"></select>
            <button id="prep-btn" class="btn" onclick="runInterviewPrep()">Generate Prep Kit</button>
          </div>
          <div id="prep-thinking" class="thinking hidden" style="margin-bottom:12px;">
            <div class="dots"><span></span><span></span><span></span></div>
            <span>Synthesizing technical, STAR, and architecture prompts...</span>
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

        <section id="tab-sent" class="hidden">
          <div class="section-head" style="margin-top:0;">
            <h3 class="section-title">Sent Mails & Dry-Run Outbox</h3>
            <span class="section-meta">All dispatched, mailto, and .eml preview emails</span>
          </div>
          <div id="sent-list"></div>
        </section>

        <section id="tab-settings" class="hidden">
          <div class="two-col">
            <div class="card">
              <div class="section-title" style="margin-bottom:14px;">AI / LLM Provider</div>
              <div class="field"><label>Provider</label>
                <select id="set-llm-prov">
                  <option value="openai">openai</option>
                  <option value="gemini">gemini</option>
                  <option value="anthropic">anthropic</option>
                  <option value="groq">groq</option>
                  <option value="openrouter">openrouter</option>
                  <option value="ollama">ollama (local free)</option>
                  <option value="custom">custom</option>
                </select>
              </div>
              <div class="field"><label>Model</label><input id="set-llm-model" type="text" /></div>
              <div class="field"><label>API Key (leave blank to keep)</label><input id="set-llm-key" type="password" placeholder="sk-..." /></div>
              <div class="row" style="margin-bottom:0;">
                <button class="btn" onclick="saveLLM()">Save AI Settings</button>
                <button class="btn btn-ghost" onclick="testLLM()">Test Connection</button>
              </div>
            </div>

            <div class="card">
              <div class="section-title" style="margin-bottom:14px;">SMTP Auto-Mail</div>
              <div class="field"><label>SMTP Host</label><input id="set-smtp-host" type="text" /></div>
              <div class="field"><label>SMTP Port</label><input id="set-smtp-port" type="number" /></div>
              <div class="field"><label>Email / Username</label><input id="set-smtp-user" type="text" /></div>
              <div class="field"><label>App Password (leave blank to keep)</label><input id="set-smtp-pass" type="password" /></div>
              <div class="field"><label><input id="set-smtp-dry" type="checkbox" style="margin-right:8px;" />Dry-Run Safe Mode (.eml preview)</label></div>
              <div class="row" style="margin-bottom:0;">
                <button class="btn" onclick="saveSMTP()">Save SMTP</button>
                <button class="btn btn-ghost" onclick="testSMTP()">Test SMTP</button>
              </div>
            </div>
          </div>

          <div class="card" style="margin-top:14px;">
            <div class="row" style="justify-content:space-between;margin-bottom:12px;">
              <div class="section-title">Candidate Profile</div>
              <div class="row" style="margin-bottom:0;">
                <button class="btn btn-ghost btn-sm" onclick="openAutofillModal()">AI Auto-Fill from Resume</button>
                <button class="btn btn-ghost btn-sm" onclick="aiImproveProfile()">AI Polish Summary</button>
              </div>
            </div>
            <div class="two-col" style="margin-bottom:0;">
              <div class="field"><label>Full Name</label><input id="set-prof-name" type="text" /></div>
              <div class="field"><label>Email</label><input id="set-prof-email" type="text" /></div>
              <div class="field"><label>Location</label><input id="set-prof-loc" type="text" /></div>
              <div class="field"><label>Headline / Target Role</label><input id="set-prof-head" type="text" /></div>
              <div class="field"><label>Years of Experience</label><input id="set-prof-yrs" type="number" /></div>
              <div class="field"><label>Min Target Salary (Annual USD)</label><input id="set-prof-sal" type="number" /></div>
            </div>
            <div class="field"><label><input id="set-prof-remote" type="checkbox" style="margin-right:8px;" />Prefer Remote Roles when auto-scraping</label></div>
            <div class="field"><label>Skills (comma-separated)</label><input id="set-prof-skills" type="text" /></div>
            <div class="field"><label>Summary</label><textarea id="set-prof-sum" rows="3"></textarea></div>
            <button class="btn" onclick="saveProfile()">Save Profile</button>
          </div>

          <div class="card" style="margin-top:14px;">
            <div class="row" style="justify-content:space-between;margin-bottom:10px;">
              <span class="section-title">Data & Fresh Start Management</span>
              <span class="section-meta">Clear cached jobs, applications, resumes, or reset all</span>
            </div>
            <div class="row" style="margin-bottom:0;">
              <button class="btn btn-ghost btn-sm" onclick="clearData('jobs')">Clear Cached Jobs</button>
              <button class="btn btn-ghost btn-sm" onclick="clearData('applications')">Clear Applications</button>
              <button class="btn btn-ghost btn-sm" onclick="clearData('resumes')">Clear Resumes</button>
              <button class="btn btn-ghost btn-sm" onclick="clearData('outbox')">Clear Outbox</button>
              <button class="btn btn-ghost btn-sm" onclick="clearData('chat')">Clear Chat</button>
              <button class="btn btn-sm" onclick="clearData('all')">Fresh Start (Reset All)</button>
            </div>
          </div>
        </section>
      </main>
    </div>
  </div>

  <!-- AI Mandatory Setup Gate Modal -->
  <div id="ai-gate-modal" class="modal-backdrop hidden">
    <div class="modal" style="max-width:480px;">
      <div class="row" style="justify-content:space-between;margin-bottom:8px;">
        <span class="section-title" style="color:var(--accent);">AI Configuration Required</span>
        <span class="pill pill-accent">Mandatory</span>
      </div>
      <div class="section-meta" style="margin-bottom:14px;">JobKingoAI requires an active AI provider to match jobs, tailor resumes, and power chat. Choose a provider (or select Ollama for free local AI).</div>
      <div class="field"><label>Provider</label>
        <select id="gate-prov">
          <option value="openai">openai</option>
          <option value="gemini">gemini</option>
          <option value="anthropic">anthropic</option>
          <option value="groq">groq</option>
          <option value="openrouter">openrouter</option>
          <option value="ollama">ollama (local free)</option>
          <option value="custom">custom</option>
        </select>
      </div>
      <div class="field"><label>Model (optional)</label><input id="gate-model" type="text" placeholder="Leave blank for provider default" /></div>
      <div class="field"><label>API Key (not needed for Ollama)</label><input id="gate-key" type="password" placeholder="Paste API key..." /></div>
      <div class="row" style="margin-bottom:0;justify-content:flex-end;">
        <button id="gate-save-btn" class="btn" onclick="saveGateAI()">Save & Unlock Platform</button>
      </div>
    </div>
  </div>

  <!-- Bulk Apply Modal -->
  <div id="bulk-modal" class="modal-backdrop hidden">
    <div class="modal">
      <div class="row" style="justify-content:space-between;margin-bottom:10px;">
        <span class="section-title">Bulk Prepare & Review Queue</span>
        <button class="btn btn-ghost btn-sm" onclick="closeBulkModal()">Close</button>
      </div>
      <div class="section-meta" style="margin-bottom:12px;">Review or edit every prepared email below before sending. Placeholders and duplicates are automatically blocked.</div>
      <div id="bulk-queue-list"></div>
      <div class="row" style="margin-top:14px;margin-bottom:0;justify-content:flex-end;">
        <button class="btn btn-ghost" onclick="closeBulkModal()">Cancel</button>
        <button id="bulk-send-btn" class="btn" onclick="sendBulkQueue()">Send All Valid Emails</button>
      </div>
    </div>
  </div>

  <!-- Resume Edit Modal -->
  <div id="resume-modal" class="modal-backdrop hidden">
    <div class="modal">
      <div class="row" style="justify-content:space-between;margin-bottom:10px;">
        <span class="section-title" id="rmodal-title">Edit / Improve Resume</span>
        <button class="btn btn-ghost btn-sm" onclick="closeResumeModal()">Close</button>
      </div>
      <div class="row">
        <input id="rmodal-instr" type="text" placeholder="AI instruction (e.g. 'Tighten bullets and highlight FastAPI + AWS')..." />
        <button id="rmodal-ai-btn" class="btn btn-ghost" onclick="aiImproveResume()">AI Improve</button>
      </div>
      <div class="field"><label>Resume Markdown</label><textarea id="rmodal-md" rows="14" style="font-family:var(--mono);font-size:12px;"></textarea></div>
      <div class="row" style="margin-bottom:0;justify-content:flex-end;">
        <button class="btn btn-ghost" onclick="closeResumeModal()">Cancel</button>
        <button id="rmodal-save-btn" class="btn" onclick="saveResumeEdit()">Save & Rebuild PDF</button>
      </div>
    </div>
  </div>

  <!-- Autofill Modal -->
  <div id="autofill-modal" class="modal-backdrop hidden">
    <div class="modal">
      <div class="row" style="justify-content:space-between;margin-bottom:10px;">
        <span class="section-title">AI Auto-Fill Profile from Resume Text</span>
        <button class="btn btn-ghost btn-sm" onclick="closeAutofillModal()">Close</button>
      </div>
      <div class="field"><label>Paste your resume text or Markdown</label><textarea id="af-text" rows="10" placeholder="Paste your resume here..."></textarea></div>
      <div class="row" style="margin-bottom:0;justify-content:flex-end;">
        <button class="btn btn-ghost" onclick="closeAutofillModal()">Cancel</button>
        <button id="af-btn" class="btn" onclick="runAutofill()">Parse & Auto-Fill Profile</button>
      </div>
    </div>
  </div>

  <script>
    let allJobs = [];
    let currentFiltered = [];
    let currentPage = 1;
    let selectedJobIndices = new Set();
    let currentJobIdx = null;
    let currentPrepPdf = '';
    let currentResumeFile = '';
    let bulkQueue = [];

    // Theme init
    (function initTheme() {
      const saved = localStorage.getItem('jk_theme') || 'dark';
      document.documentElement.setAttribute('data-theme', saved);
      const btn = document.getElementById('theme-btn');
      if (btn) btn.textContent = saved === 'dark' ? 'Light Mode' : 'Dark Mode';
    })();

    function toggleTheme() {
      const cur = document.documentElement.getAttribute('data-theme') || 'dark';
      const next = cur === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      localStorage.setItem('jk_theme', next);
      document.getElementById('theme-btn').textContent = next === 'dark' ? 'Light Mode' : 'Dark Mode';
    }

    function toggleSidebar() { document.getElementById('sidebar').classList.toggle('open'); }

    function showBanner(msg) {
      const b = document.getElementById('status-banner');
      if (!msg) { b.classList.add('hidden'); return; }
      b.textContent = msg; b.classList.remove('hidden');
      setTimeout(() => b.classList.add('hidden'), 6000);
    }

    function showTab(name, title, btn) {
      document.querySelectorAll('main section').forEach(s => s.classList.add('hidden'));
      document.getElementById('tab-' + name).classList.remove('hidden');
      document.querySelectorAll('#tabs button').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      if (title) document.getElementById('topbar-title').textContent = title;
      document.getElementById('sidebar').classList.remove('open');
    }

    function esc(str) {
      return String(str || '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
    }

    async function api(url, opts) {
      const r = await fetch(url, opts);
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.error || data.message || ('HTTP ' + r.status));
      return data;
    }

    function scoreSentiment(score) {
      if (score >= 85) return {label: 'Strong Fit', cls: 'pill-good'};
      if (score >= 70) return {label: 'Good Fit', cls: 'pill-accent'};
      if (score >= 50) return {label: 'Moderate', cls: 'pill-royal'};
      return {label: 'Stretch', cls: ''};
    }

    function renderBarChart(containerId, items) {
      const maxVal = Math.max(1, ...items.map(x => x.val));
      document.getElementById(containerId).innerHTML = items.map(x => {
        const pct = Math.round((x.val / maxVal) * 100);
        return `
          <div style="margin-bottom:9px;">
            <div class="row" style="justify-content:space-between;margin-bottom:3px;">
              <span class="section-meta">${esc(x.label)}</span>
              <span class="section-meta">${x.val}</span>
            </div>
            <div style="height:6px;background:var(--surface-3);border-radius:999px;overflow:hidden;">
              <div style="height:100%;width:${pct}%;background:linear-gradient(90deg,var(--royal),var(--accent));transition:width 0.5s var(--ease);"></div>
            </div>
          </div>`;
      }).join('');
    }

    function updateBulkMeta() {
      document.getElementById('bulk-count-meta').textContent = selectedJobIndices.size + ' selected';
    }
    function toggleSelectJob(idx, ev) {
      ev.stopPropagation();
      if (selectedJobIndices.has(idx)) selectedJobIndices.delete(idx);
      else selectedJobIndices.add(idx);
      updateBulkMeta();
    }
    function selectPageJobs() {
      const pageSize = parseInt(document.getElementById('page-size').value || '20', 10);
      const slice = currentFiltered.slice((currentPage - 1) * pageSize, currentPage * pageSize);
      slice.forEach(x => selectedJobIndices.add(x.origIdx));
      renderJobs(); updateBulkMeta();
    }
    function selectTopJobs() {
      allJobs.forEach((j, i) => { if ((j.match_score || 0) >= 70) selectedJobIndices.add(i + 1); });
      renderJobs(); updateBulkMeta();
    }
    function clearSelection() { selectedJobIndices.clear(); renderJobs(); updateBulkMeta(); }
    async function pruneNoEmailJobs() {
      try {
        const res = await api('/api/jobs/prune-no-email', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
        showBanner('Removed ' + res.removed + ' jobs without recruiter emails.');
        clearSelection();
        await loadAll();
      } catch (err) { showBanner(err.message); }
    }

    function resetPageAndRender() { currentPage = 1; renderJobs(); }
    function changePage(delta) { currentPage += delta; renderJobs(); }

    function renderJobs() {
      const remoteMode = document.getElementById('filter-remote').value;
      const locVal = document.getElementById('filter-location').value.toLowerCase();
      const minScore = parseInt(document.getElementById('filter-score').value || '0', 10);
      const emailMode = document.getElementById('filter-email').value;
      const sortBy = document.getElementById('filter-sort').value;
      const q = document.getElementById('filter-text').value.trim().toLowerCase();
      const pageSize = parseInt(document.getElementById('page-size').value || '20', 10);

      currentFiltered = allJobs.map((j, i) => ({j, origIdx: i + 1})).filter(({j}) => {
        if (remoteMode === 'remote' && !j.remote) return false;
        if (remoteMode === 'onsite' && j.remote) return false;
        if (locVal && !(j.location || '').toLowerCase().includes(locVal)) return false;
        if ((j.match_score || 0) < minScore) return false;
        if (emailMode === 'has_email' && !(j.apply_email || '').trim()) return false;
        if (emailMode === 'no_email' && (j.apply_email || '').trim()) return false;
        if (q) {
          const hay = (j.title + ' ' + j.company + ' ' + (j.matched_skills||[]).join(' ') + ' ' + (j.tags||[]).join(' ')).toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      if (sortBy === 'company') currentFiltered.sort((a, b) => (a.j.company || '').localeCompare(b.j.company || ''));
      else if (sortBy === 'title') currentFiltered.sort((a, b) => (a.j.title || '').localeCompare(b.j.title || ''));
      else currentFiltered.sort((a, b) => (b.j.match_score || 0) - (a.j.match_score || 0));

      const totalPages = Math.max(1, Math.ceil(currentFiltered.length / pageSize));
      currentPage = Math.max(1, Math.min(currentPage, totalPages));
      const slice = currentFiltered.slice((currentPage - 1) * pageSize, currentPage * pageSize);

      document.getElementById('jobs-count-meta').textContent = currentFiltered.length + ' of ' + allJobs.length + ' jobs';
      document.getElementById('pg-info').textContent = 'Page ' + currentPage + ' / ' + totalPages;
      document.getElementById('pg-prev').disabled = currentPage <= 1;
      document.getElementById('pg-next').disabled = currentPage >= totalPages;

      document.getElementById('jobs-list').innerHTML = slice.map(({j, origIdx}) => {
        const s = scoreSentiment(j.match_score);
        const selCls = origIdx === currentJobIdx ? 'selected' : '';
        const checked = selectedJobIndices.has(origIdx) ? 'checked' : '';
        return `
        <div class="job-card ${selCls}" onclick="selectJob(${origIdx})">
          <div class="row" style="justify-content:space-between;margin-bottom:5px;">
            <div class="row" style="margin-bottom:0;gap:8px;">
              <input type="checkbox" ${checked} onclick="toggleSelectJob(${origIdx}, event)" />
              <span style="font-weight:500;font-size:13.5px;">#${origIdx} ${esc(j.title)}</span>
            </div>
            <span class="pill ${s.cls}">${j.match_score}% · ${s.label} <span class="sentiment-bar"><span class="sentiment-fill" style="width:${j.match_score}%"></span></span></span>
          </div>
          <div class="section-meta">${esc(j.company)} · ${j.remote ? 'Remote' : 'Onsite'} · ${esc(j.location)} · ${esc(j.apply_email || 'Web URL')}</div>
          <div style="margin-top:8px;display:flex;flex-wrap:wrap;gap:5px;">
            ${(j.matched_skills||[]).slice(0,5).map(sk => `<span class="pill">${esc(sk)}</span>`).join('')}
          </div>
        </div>`;
      }).join('') || '<div class="empty-state">No jobs match the current filters.</div>';
    }

    function selectJob(jobIdx) {
      currentJobIdx = jobIdx;
      renderJobs();
      const j = allJobs[jobIdx - 1];
      if (!j) return;
      document.getElementById('pane-empty').classList.add('hidden');
      document.getElementById('pane-content').classList.remove('hidden');
      const s = scoreSentiment(j.match_score);
      document.getElementById('dp-title').textContent = '#' + jobIdx + ' ' + j.title + ' · ' + j.company;
      const scoreEl = document.getElementById('dp-score');
      scoreEl.textContent = j.match_score + '% · ' + s.label;
      scoreEl.className = 'pill ' + s.cls;
      document.getElementById('dp-meta').textContent =
        (j.remote ? 'Remote' : 'Onsite') + ' · ' + j.location + ' · ' + (j.apply_email || 'Web Apply') + ' · Salary: ' + (j.salary_fit || 'N/A');

      const ev = j.skill_evidence || {};
      const evKeys = Object.keys(ev);
      document.getElementById('dp-evidence').innerHTML = evKeys.length
        ? '<div class="section-meta" style="margin-bottom:4px;">Resume Skill Evidence:</div>' +
          evKeys.slice(0, 5).map(k => `<div class="app-sub"><strong style="color:var(--text);font-weight:500;">${esc(k)}:</strong> ${esc((ev[k]||[])[0] || '')}</div>`).join('')
        : '';
      const aiBox = document.getElementById('dp-ai-box');
      if (j.ai_notes) { aiBox.textContent = j.ai_notes; aiBox.classList.remove('hidden'); }
      else { aiBox.classList.add('hidden'); }
      document.getElementById('dp-desc').textContent = j.description || 'No description provided.';
      const urlBtn = document.getElementById('dp-url');
      if (j.url) { urlBtn.href = j.url; urlBtn.classList.remove('hidden'); } else { urlBtn.classList.add('hidden'); }
      switchPaneTab('details');
    }

    async function switchPaneTab(tab) {
      document.getElementById('ptab-details').classList.toggle('active', tab === 'details');
      document.getElementById('ptab-apply').classList.toggle('active', tab === 'apply');
      document.getElementById('pane-details-body').classList.toggle('hidden', tab !== 'details');
      document.getElementById('pane-apply-body').classList.toggle('hidden', tab !== 'apply');
      if (tab === 'apply' && currentJobIdx) {
        await preparePaneApply(currentJobIdx);
      }
    }

    async function preparePaneApply(jobIdx) {
      try {
        document.getElementById('dp-val').textContent = 'Preparing tailored PDF & email...';
        const data = await api('/api/apply/prepare', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({job_index: jobIdx})
        });
        currentPrepPdf = data.pdf_path;
        document.getElementById('dp-val').textContent = 'Validation: ' + data.score + '/100 (' + (data.passed ? 'PASSED' : 'CHECK WARNINGS') + ')';
        document.getElementById('dp-to').value = data.to_email || '';
        document.getElementById('dp-subj').value = data.subject || '';
        document.getElementById('dp-body').value = data.body || '';
        document.getElementById('dp-pdf').textContent = 'Attached PDF: ' + data.pdf_file + ' (attach manually if using Mailto/Gmail)';
        document.getElementById('dp-dl-pdf').href = '/api/resumes/download?file=' + encodeURIComponent(data.pdf_file);
      } catch (err) { showBanner(err.message); }
    }

    async function openMailtoApply(mode) {
      if (!currentJobIdx) return;
      try {
        const res = await api('/api/apply/mailto', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({
            job_index: currentJobIdx,
            mode: mode,
            to_email: document.getElementById('dp-to').value,
            subject: document.getElementById('dp-subj').value,
            body: document.getElementById('dp-body').value,
            pdf_path: currentPrepPdf,
          })
        });
        window.open(res.url, '_blank');
        showBanner('Opened ' + (mode === 'gmail' ? 'Gmail' : 'Mail app') + '! Attach your downloaded PDF and hit Send.');
        await loadAll();
      } catch (err) { showBanner('Mailto blocked: ' + err.message); }
    }

    function quickRewrite(instr) { document.getElementById('dp-ai-instr').value = instr; aiRewritePaneEmail(); }
    async function aiRewritePaneEmail() {
      if (!currentJobIdx) return;
      const btn = document.getElementById('dp-rewrite-btn'); btn.disabled = true;
      try {
        const res = await api('/api/apply/rewrite', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({ job_index: currentJobIdx, body: document.getElementById('dp-body').value, instruction: document.getElementById('dp-ai-instr').value || 'Make concise' })
        });
        document.getElementById('dp-body').value = res.body;
        showBanner('AI rewrote email draft.');
      } catch (err) { showBanner(err.message); }
      finally { btn.disabled = false; }
    }

    async function sendPaneApply() {
      if (!currentJobIdx) return;
      const btn = document.getElementById('dp-send-btn'); btn.disabled = true;
      try {
        const res = await api('/api/apply/send', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({
            job_index: currentJobIdx, to_email: document.getElementById('dp-to').value,
            subject: document.getElementById('dp-subj').value, body: document.getElementById('dp-body').value, pdf_path: currentPrepPdf,
          })
        });
        showBanner(res.message || 'Sent!'); await loadAll();
      } catch (err) { showBanner('Blocked: ' + err.message); }
      finally { btn.disabled = false; }
    }

    async function openBulkModal() {
      const btn = document.getElementById('bulk-prep-btn'); btn.disabled = true;
      showBanner('Preparing bulk applications...');
      try {
        const indices = Array.from(selectedJobIndices);
        const res = await api('/api/bulk/prepare', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({job_indices: indices})
        });
        bulkQueue = res.items || [];
        renderBulkQueue();
        document.getElementById('bulk-modal').classList.remove('hidden');
        showBanner('');
      } catch (err) { showBanner(err.message); }
      finally { btn.disabled = false; }
    }
    function closeBulkModal() { document.getElementById('bulk-modal').classList.add('hidden'); }
    function removeBulkItem(i) { bulkQueue.splice(i, 1); renderBulkQueue(); }

    function renderBulkQueue() {
      document.getElementById('bulk-queue-list').innerHTML = bulkQueue.length
        ? bulkQueue.map((item, i) => `
          <div class="card" style="margin-bottom:10px;padding:12px;">
            <div class="row" style="justify-content:space-between;margin-bottom:6px;">
              <span style="font-weight:500;">${esc(item.job_title)} · ${esc(item.company)}</span>
              <div class="row" style="margin-bottom:0;">
                ${item.duplicate
                  ? `<span class="pill pill-accent">${esc(item.duplicate)}</span>`
                  : `<span class="pill ${item.passed ? 'pill-good' : 'pill-royal'}">${item.score}/100</span>`}
                <button class="btn btn-ghost btn-sm" onclick="removeBulkItem(${i})">Remove</button>
              </div>
            </div>
            ${item.duplicate ? '' : `
              <div class="two-col" style="margin-bottom:6px;gap:8px;">
                <input type="text" value="${esc(item.to_email)}" placeholder="Recipient email (blank = save)" onchange="bulkQueue[${i}].to_email=this.value" />
                <input type="text" value="${esc(item.subject)}" onchange="bulkQueue[${i}].subject=this.value" />
              </div>
              <textarea rows="3" onchange="bulkQueue[${i}].body=this.value">${esc(item.body)}</textarea>
            `}
          </div>`).join('')
        : '<div class="empty-state">No jobs queued. Select jobs on the left or ensure you have 70%+ matches.</div>';
    }

    async function sendBulkQueue() {
      const valid = bulkQueue.filter(x => !x.duplicate);
      if (!valid.length) { showBanner('No valid non-duplicate items to send.'); return; }
      const btn = document.getElementById('bulk-send-btn'); btn.disabled = true;
      try {
        const res = await api('/api/bulk/send', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({items: valid})
        });
        closeBulkModal();
        const okCount = (res.results || []).filter(r => r.ok).length;
        showBanner('Bulk apply complete: ' + okCount + '/' + valid.length + ' processed.');
        clearSelection();
        await loadAll();
      } catch (err) { showBanner(err.message); }
      finally { btn.disabled = false; }
    }

    async function loadAll() {
      try {
        const [analytics, apps, jobs, hist, fups, resumes, settings, sentMails] = await Promise.all([
          api('/api/analytics'), api('/api/applications'), api('/api/jobs'),
          api('/api/chat/history'), api('/api/followups'), api('/api/resumes'), api('/api/settings'),
          api('/api/sent-mails'),
        ]);

        allJobs = jobs;
        const gate = document.getElementById('ai-gate-modal');
        if (settings.llm && !settings.llm.ready) {
          document.getElementById('gate-prov').value = settings.llm.provider || 'openai';
          gate.classList.remove('hidden');
        } else if (gate) {
          gate.classList.add('hidden');
        }
        document.getElementById('hdr-status').textContent =
          (settings.llm.ready ? settings.llm.provider : 'AI Required') + ' · ' + (settings.smtp.dry_run ? 'Dry-Run' : 'Live SMTP');

        document.getElementById('nav-b-jobs').textContent = jobs.length;
        document.getElementById('nav-b-chat').textContent = hist.length;
        document.getElementById('nav-b-resumes').textContent = resumes.length;
        document.getElementById('nav-b-fups').textContent = fups.length;
        document.getElementById('nav-b-sent').textContent = sentMails.length;

        const pScore = settings.profile_score || 0;
        const steps = [
          {done: Boolean(settings.llm.ready), title: '1. AI Engine', desc: settings.llm.ready ? settings.llm.provider : 'Configure API key', tabIdx: 7},
          {done: pScore >= 80, title: '2. Primary Profile', desc: pScore + '% ready', tabIdx: 7},
          {done: jobs.length > 0, title: '3. Live Jobs', desc: jobs.length + ' scraped', tabIdx: 1},
          {done: sentMails.length > 0, title: '4. Applications Sent', desc: sentMails.length + ' sent / drafted', tabIdx: 6},
          {done: analytics.interviews > 0 || fups.length > 0, title: '5. Interview & Follow-Up', desc: analytics.interviews + ' interviews', tabIdx: 4},
        ];
        const doneCnt = steps.filter(s => s.done).length;
        document.getElementById('guided-pct').textContent = doneCnt + '/5 Complete';
        document.getElementById('guided-steps').innerHTML = steps.map(s => `
          <div class="app-item" style="margin-bottom:0;cursor:pointer;border-color:${s.done ? 'rgba(16,185,129,0.35)' : 'var(--border)'}" onclick="document.querySelectorAll('#tabs button')[${s.tabIdx}].click()">
            <div class="row" style="justify-content:space-between;margin-bottom:4px;">
              <span style="font-size:12.5px;font-weight:500;">${esc(s.title)}</span>
              <span class="pill ${s.done ? 'pill-good' : 'pill-accent'}">${s.done ? 'Done' : 'Next →'}</span>
            </div>
            <div class="section-meta">${esc(s.desc)}</div>
          </div>`).join('');
        document.getElementById('side-prof-pct').textContent = pScore + '%';
        document.getElementById('side-prof-bar').style.width = pScore + '%';
        document.getElementById('prof-score-pill').textContent = pScore + '%';
        document.getElementById('prof-score-detail').textContent = settings.profile_missing && settings.profile_missing.length
          ? 'Missing: ' + settings.profile_missing.join(', ')
          : 'All core resume & application fields complete.';

        document.getElementById('metrics').innerHTML = [
          ['Cached Jobs', analytics.total_jobs],
          ['High Match 70%+', analytics.high_match],
          ['Applications', analytics.total_apps],
          ['Interviews', analytics.interviews],
          ['Response Rate', analytics.response_rate_pct + '%'],
          ['Avg Match', analytics.avg_applied_match_score + '%'],
        ].map(([l, v], idx) =>
          `<div class="card" style="animation-delay:${idx * 30}ms"><div class="metric-val">${v}</div><div class="metric-lbl">${l}</div></div>`
        ).join('');

        const stages = ['Saved', 'Dry-Run', 'Emailed', 'Applied', 'Interview', 'Offer'];
        document.getElementById('funnel-meta').textContent = apps.length + ' tracked';
        renderBarChart('chart-funnel', stages.map(st => ({label: st, val: apps.filter(a => a.status === st).length})));
        renderBarChart('chart-dist', [
          {label: '85-100% (Strong)', val: jobs.filter(j => j.match_score >= 85).length},
          {label: '70-84% (Good)', val: jobs.filter(j => j.match_score >= 70 && j.match_score < 85).length},
          {label: '50-69% (Moderate)', val: jobs.filter(j => j.match_score >= 50 && j.match_score < 70).length},
          {label: '0-49% (Stretch)', val: jobs.filter(j => j.match_score < 50).length},
        ]);

        document.getElementById('top-skills').innerHTML =
          (analytics.top_matched_skills || []).map(s => `<span class="pill pill-royal">${esc(s)}</span>`).join('') || '<span class="section-meta">No matched skills yet</span>';

        document.getElementById('pipeline-meta').textContent = apps.length + ' total tracked';
        document.getElementById('pipeline').innerHTML = stages.map(st => {
          const items = apps.filter(a => a.status === st);
          return `<div class="stage-col"><div class="stage-head"><span>${st}</span><span class="section-meta">${items.length}</span></div>` +
            (items.length ? items.map(a => `
              <div class="app-item">
                <div class="app-title">${esc(a.job_title)}</div>
                <div class="app-sub">${esc(a.company)} · ${a.match_score}%</div>
                <select onchange="updateStage(${a.id}, this.value)" style="margin-top:8px;width:100%;font-size:12px;padding:5px 8px;">
                  ${stages.concat(['Rejected']).map(opt => `<option value="${opt}" ${opt===a.status?'selected':''}>${opt}</option>`).join('')}
                </select>
              </div>`).join('') : '<div class="section-meta" style="padding:8px 0;">Empty</div>') + `</div>`;
        }).join('');

        const locs = Array.from(new Set(jobs.map(j => (j.location || '').trim()).filter(Boolean))).sort();
        const locSel = document.getElementById('filter-location');
        const prevLoc = locSel.value;
        locSel.innerHTML = '<option value="">All Locations</option>' + locs.map(l => `<option value="${esc(l)}">${esc(l)}</option>`).join('');
        if (locs.includes(prevLoc)) locSel.value = prevLoc;
        renderJobs();

        document.getElementById('prep-job-select').innerHTML = jobs.length
          ? jobs.slice(0, 40).map((j, i) => `<option value="${i+1}">#${i+1} ${esc(j.title)} · ${esc(j.company)} (${j.match_score}%)</option>`).join('')
          : '<option value="1">No jobs loaded yet</option>';

        const box = document.getElementById('chat-box');
        box.innerHTML = hist.length
          ? hist.map(m => `
            <div class="msg-wrap ${m.role}">
              <span class="msg-role">${m.role === 'user' ? 'You' : 'JobKingoAI'}</span>
              <div class="msg ${m.role}">${esc(m.content)}</div>
            </div>`).join('')
          : '<div class="empty-state">Start a conversation below or click a quick prompt.</div>';
        box.scrollTop = box.scrollHeight;

        document.getElementById('resumes-list').innerHTML = resumes.length
          ? resumes.map(r => `
            <div class="card" style="margin-bottom:10px;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;">
              <div><div class="app-title">${esc(r.name)}</div><div class="app-sub">${r.size_kb} KB</div></div>
              <div class="row" style="margin-bottom:0;">
                <button class="btn btn-ghost btn-sm" onclick="openResumeModal('${esc(r.name)}')">Edit / AI Improve</button>
                <a class="btn btn-sm" href="/api/resumes/download?file=${encodeURIComponent(r.name)}" target="_blank">Open / Download PDF</a>
              </div>
            </div>`).join('')
          : '<div class="empty-state">No generated PDF resumes yet.</div>';

        document.getElementById('followups-list').innerHTML = fups.length
          ? fups.map(a => `
            <div class="card" style="margin-bottom:10px;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;">
              <div><div class="app-title">${esc(a.job_title)} · ${esc(a.company)}</div><div class="app-sub">${esc(a.apply_email)} · ${esc(a.status)}</div></div>
              <button class="btn btn-ghost btn-sm" onclick="sendFollowup(${a.id}, this)">Send Follow-Up</button>
            </div>`).join('')
          : '<div class="empty-state">No emailed applications ready for follow-up yet.</div>';

        document.getElementById('sent-list').innerHTML = sentMails.length
          ? sentMails.map(m => `
            <div class="card" style="margin-bottom:10px;">
              <div class="row" style="justify-content:space-between;margin-bottom:6px;">
                <span class="app-title">${esc(m.job_title)} · ${esc(m.company)}</span>
                <span class="pill ${m.status === 'Emailed' ? 'pill-good' : 'pill-accent'}">${esc(m.status)}</span>
              </div>
              <div class="section-meta" style="margin-bottom:8px;">To: ${esc(m.to_email || 'N/A')} · ${esc(m.updated_at || '')} ${m.resume_file ? '· PDF: ' + esc(m.resume_file) : ''}</div>
              <div style="white-space:pre-wrap;font-size:12.5px;color:var(--text-secondary);background:var(--surface-2);border:1px solid var(--border);border-radius:8px;padding:10px;max-height:180px;overflow-y:auto;">${esc(m.body || m.notes || '')}</div>
              ${m.resume_file ? `<div style="margin-top:8px;"><a class="btn btn-ghost btn-sm" href="/api/resumes/download?file=${encodeURIComponent(m.resume_file)}" target="_blank">Open Attached PDF</a></div>` : ''}
            </div>`).join('')
          : '<div class="empty-state">No sent emails or dry-run previews yet.</div>';

        document.getElementById('set-llm-prov').value = settings.llm.provider || 'openai';
        document.getElementById('set-llm-model').value = settings.llm.model || '';
        document.getElementById('set-smtp-host').value = settings.smtp.host || 'smtp.gmail.com';
        document.getElementById('set-smtp-port').value = settings.smtp.port || 587;
        document.getElementById('set-smtp-user').value = settings.smtp.username || '';
        document.getElementById('set-smtp-dry').checked = Boolean(settings.smtp.dry_run);
        document.getElementById('set-prof-name').value = settings.profile.full_name || '';
        document.getElementById('set-prof-email').value = settings.profile.email || '';
        document.getElementById('set-prof-loc').value = settings.profile.location || 'Remote';
        document.getElementById('set-prof-head').value = settings.profile.headline || '';
        document.getElementById('set-prof-yrs').value = settings.profile.experience_years || 0;
        document.getElementById('set-prof-sal').value = settings.profile.min_salary || 0;
        document.getElementById('set-prof-remote').checked = Boolean(settings.profile.preferred_remote);
        document.getElementById('set-prof-skills').value = (settings.profile.skills || []).join(', ');
        document.getElementById('set-prof-sum').value = settings.profile.summary || '';
      } catch (err) { showBanner('Sync error: ' + err.message); }
    }

    async function updateStage(id, status) {
      try { await api('/api/applications/status', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({id, status}) }); await loadAll(); }
      catch (err) { showBanner(err.message); }
    }
    async function searchJobs() {
      const q = document.getElementById('search-q').value || 'python';
      const btn = document.getElementById('search-btn'); const think = document.getElementById('search-thinking');
      btn.disabled = true; think.classList.remove('hidden');
      try { const res = await api('/api/search', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({query: q}) }); showBanner('Found ' + res.count + ' jobs.'); await loadAll(); }
      catch (err) { showBanner(err.message); }
      finally { btn.disabled = false; think.classList.add('hidden'); }
    }
    async function searchForMe() {
      const btn = document.getElementById('forme-btn'); const think = document.getElementById('search-thinking');
      btn.disabled = true; think.classList.remove('hidden');
      try { const res = await api('/api/for-me', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' }); showBanner('Scraped ' + res.count + ' profile-matched jobs.'); await loadAll(); }
      catch (err) { showBanner(err.message); }
      finally { btn.disabled = false; think.classList.add('hidden'); }
    }
    function sendChip(text) { document.getElementById('chat-in').value = text; sendChat(); }
    async function sendChat() {
      const inp = document.getElementById('chat-in'); const btn = document.getElementById('chat-btn'); const think = document.getElementById('chat-thinking');
      const msg = inp.value.trim(); if (!msg) return; inp.value = '';
      btn.disabled = true; think.classList.remove('hidden');
      const box = document.getElementById('chat-box');
      box.insertAdjacentHTML('beforeend', `<div class="msg-wrap user"><span class="msg-role">You</span><div class="msg user">${esc(msg)}</div></div>`);
      box.scrollTop = box.scrollHeight;
      try { await api('/api/chat', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({message: msg}) }); await loadAll(); }
      catch (err) { showBanner('Chat error: ' + err.message); }
      finally { btn.disabled = false; think.classList.add('hidden'); }
    }
    async function generateGeneralResume() {
      const think = document.getElementById('resume-thinking'); if (think) think.classList.remove('hidden');
      try { const res = await api('/api/resumes/generate', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' }); showBanner('Resume saved: ' + res.file); await loadAll(); }
      catch (err) { showBanner(err.message); }
      finally { if (think) think.classList.add('hidden'); }
    }
    async function generateJobResume(jobIdx, btn) {
      if (btn) btn.disabled = true;
      try { const res = await api('/api/resumes/generate', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({job_index: jobIdx}) }); showBanner('Tailored resume saved: ' + res.file); await loadAll(); }
      catch (err) { showBanner(err.message); }
      finally { if (btn) btn.disabled = false; }
    }
    async function runJobAIMatch() {
      if (!currentJobIdx) return;
      const btn = document.getElementById('dp-ai-btn'); btn.disabled = true; btn.textContent = 'Analyzing...';
      try {
        const res = await api('/api/jobs/ai-match', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({job_index: currentJobIdx}) });
        const aiBox = document.getElementById('dp-ai-box');
        aiBox.textContent = 'AI Score: ' + res.score + '% — ' + res.summary + (res.tailored_pitch ? '\\nPitch: ' + res.tailored_pitch : '');
        aiBox.classList.remove('hidden'); await loadAll();
      } catch (err) { showBanner(err.message); }
      finally { btn.disabled = false; btn.textContent = 'AI Deep Match'; }
    }
    async function openResumeModal(fname) {
      try { const res = await api('/api/resumes/content?file=' + encodeURIComponent(fname)); currentResumeFile = fname; document.getElementById('rmodal-title').textContent = 'Edit / Improve: ' + fname; document.getElementById('rmodal-md').value = res.markdown || ''; document.getElementById('resume-modal').classList.remove('hidden'); }
      catch (err) { showBanner(err.message); }
    }
    function closeResumeModal() { document.getElementById('resume-modal').classList.add('hidden'); }
    async function aiImproveResume() {
      const btn = document.getElementById('rmodal-ai-btn'); btn.disabled = true; btn.textContent = 'Improving...';
      try { const res = await api('/api/resumes/improve', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({markdown: document.getElementById('rmodal-md').value, instruction: document.getElementById('rmodal-instr').value || 'Tighten bullets'}) }); document.getElementById('rmodal-md').value = res.markdown; showBanner('AI improved resume draft.'); }
      catch (err) { showBanner(err.message); }
      finally { btn.disabled = false; btn.textContent = 'AI Improve'; }
    }
    async function saveResumeEdit() {
      const btn = document.getElementById('rmodal-save-btn'); btn.disabled = true;
      try { const res = await api('/api/resumes/save', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({file: currentResumeFile, markdown: document.getElementById('rmodal-md').value}) }); closeResumeModal(); showBanner('Updated PDF: ' + res.file); await loadAll(); }
      catch (err) { showBanner(err.message); }
      finally { btn.disabled = false; }
    }
    function openAutofillModal() { document.getElementById('autofill-modal').classList.remove('hidden'); }
    function closeAutofillModal() { document.getElementById('autofill-modal').classList.add('hidden'); }
    async function runAutofill() {
      const btn = document.getElementById('af-btn'); btn.disabled = true; btn.textContent = 'Parsing...';
      try { const res = await api('/api/settings/profile/autofill', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({resume_text: document.getElementById('af-text').value}) }); closeAutofillModal(); showBanner(res.message); await loadAll(); }
      catch (err) { showBanner(err.message); }
      finally { btn.disabled = false; btn.textContent = 'Parse & Auto-Fill Profile'; }
    }
    async function runInterviewPrep() {
      const idx = parseInt(document.getElementById('prep-job-select').value || '1', 10);
      const btn = document.getElementById('prep-btn'); const think = document.getElementById('prep-thinking');
      btn.disabled = true; think.classList.remove('hidden');
      try {
        const data = await api('/api/interview', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({job_index: idx}) });
        document.getElementById('prep-out').innerHTML = `
          <div class="section-title" style="margin-bottom:6px;">30-Second Pitch</div><p style="margin-top:0;">${esc(data.pitch || '')}</p>
          <div class="section-title" style="margin:14px 0 6px;">Technical Questions</div><ul style="padding-left:18px;margin:0;">${(data.technical_questions||[]).map(q=>`<li style="margin-bottom:6px;">${esc(q)}</li>`).join('')}</ul>
          <div class="section-title" style="margin:14px 0 6px;">Behavioral Questions (STAR)</div><ul style="padding-left:18px;margin:0;">${(data.behavioral_questions||[]).map(q=>`<li style="margin-bottom:6px;">${esc(q)}</li>`).join('')}</ul>
          <div class="section-title" style="margin:14px 0 6px;">System Design</div><p style="margin:0;">${esc(data.system_design_prompt || '')}</p>`;
      } catch (err) { showBanner(err.message); }
      finally { btn.disabled = false; think.classList.add('hidden'); }
    }
    async function sendFollowup(appId, btn) {
      if (btn) btn.disabled = true;
      try { const res = await api('/api/followups/send', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({app_id: appId}) }); showBanner(res.message || 'Done'); await loadAll(); }
      catch (err) { showBanner(err.message); }
      finally { if (btn) btn.disabled = false; }
    }
    async function saveGateAI() {
      const btn = document.getElementById('gate-save-btn'); btn.disabled = true;
      try {
        const res = await api('/api/settings/llm', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({
            provider: document.getElementById('gate-prov').value,
            model: document.getElementById('gate-model').value,
            api_key: document.getElementById('gate-key').value,
          })
        });
        document.getElementById('gate-key').value = '';
        showBanner(res.message);
        await loadAll();
      } catch (err) { showBanner(err.message); }
      finally { btn.disabled = false; }
    }

    async function saveLLM() {
      try { const res = await api('/api/settings/llm', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ provider: document.getElementById('set-llm-prov').value, model: document.getElementById('set-llm-model').value, api_key: document.getElementById('set-llm-key').value }) }); document.getElementById('set-llm-key').value = ''; showBanner(res.message); await loadAll(); }
      catch (err) { showBanner(err.message); }
    }
    async function testLLM() {
      try { showBanner('Testing AI connection...'); const res = await api('/api/settings/llm/test', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' }); showBanner(res.message); }
      catch (err) { showBanner(err.message); }
    }
    async function saveSMTP() {
      try { const res = await api('/api/settings/smtp', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ host: document.getElementById('set-smtp-host').value, port: parseInt(document.getElementById('set-smtp-port').value || '587', 10), username: document.getElementById('set-smtp-user').value, password: document.getElementById('set-smtp-pass').value, dry_run: document.getElementById('set-smtp-dry').checked }) }); document.getElementById('set-smtp-pass').value = ''; showBanner(res.message); await loadAll(); }
      catch (err) { showBanner(err.message); }
    }
    async function testSMTP() {
      try { showBanner('Testing SMTP login...'); const res = await api('/api/settings/smtp/test', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' }); showBanner(res.message); }
      catch (err) { showBanner(err.message); }
    }
    async function saveProfile() {
      try {
        const res = await api('/api/settings/profile', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({
            full_name: document.getElementById('set-prof-name').value, email: document.getElementById('set-prof-email').value,
            location: document.getElementById('set-prof-loc').value, headline: document.getElementById('set-prof-head').value,
            experience_years: parseInt(document.getElementById('set-prof-yrs').value || '0', 10), min_salary: parseInt(document.getElementById('set-prof-sal').value || '0', 10),
            preferred_remote: document.getElementById('set-prof-remote').checked, skills: document.getElementById('set-prof-skills').value.split(',').map(s => s.trim()).filter(Boolean),
            summary: document.getElementById('set-prof-sum').value,
          })
        });
        showBanner(res.message); await loadAll();
      } catch (err) { showBanner(err.message); }
    }
    async function clearData(scope) {
      if (scope === 'all' && !confirm('Reset all cached jobs, applications, chat history, resumes, and outbox previews?')) return;
      try {
        const res = await api('/api/data/clear', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({scope})
        });
        clearSelection();
        showBanner(res.message);
        await loadAll();
      } catch (err) { showBanner(err.message); }
    }
    async function aiImproveProfile() {
      try { showBanner('Polishing profile summary with AI...'); const res = await api('/api/settings/profile/improve', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({summary: document.getElementById('set-prof-sum').value}) }); document.getElementById('set-prof-sum').value = res.summary; showBanner('Summary updated! Click Save Profile.'); }
      catch (err) { showBanner(err.message); }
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


def _execute_chat_action(ctx: WebAppContext, raw_msg: str, act: Any) -> str:
    """Execute a resolved ChatAction in the web context and return an assistant reply."""
    if act.profile_updates:
        p = ctx.config.profile
        for k, v in act.profile_updates.items():
            if k in ("full_name", "email", "phone", "location", "headline", "summary") and isinstance(v, str) and v.strip():
                setattr(p, k, v.strip())
            elif k == "experience_years":
                try:
                    p.experience_years = max(0, int(v))
                except (TypeError, ValueError):
                    pass
            elif k == "skills" and isinstance(v, list):
                p.skills = [str(x).strip() for x in v if str(x).strip()]
            elif k == "skills_add" and isinstance(v, list):
                for x in v:
                    xs = str(x).strip()
                    if xs and xs.lower() not in {s.lower() for s in p.skills}:
                        p.skills.append(xs)
        ctx.config.save()

    action = act.action
    if action == "resume":
        jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
        job: Optional[JobListing] = None
        if act.arg.isdigit() and 1 <= int(act.arg) <= len(jobs):
            job = jobs[int(act.arg) - 1]
        md = _run_coro(generate_tailored_resume_markdown(ctx.config.profile, job, ctx.llm))
        pdf_path = save_resume_bundle(
            md,
            candidate_name=ctx.config.profile.full_name or "candidate",
            company=job.company if job else "general",
            role=job.title if job else "resume",
        )
        target = f"{job.title} at {job.company}" if job else "General Profile"
        return f"Generated ATS-standard PDF resume for {target}: {pdf_path.name} (open it in the Resumes tab)."

    if action == "for_me":
        jobs, warnings = _run_coro(fetch_jobs_for_profile(ctx.config.profile))
        scored = apply_fast_match(ctx.config.profile, jobs)
        ctx.db.upsert_jobs(scored)
        top = ", ".join(f"#{i+1} {j.title} @ {j.company} ({j.match_score}%)" for i, j in enumerate(scored[:3]))
        return f"Scraped {len(scored)} jobs matched to your profile." + (f" Top matches: {top}" if top else "")

    if action == "search":
        q = act.arg or ctx.config.default_search_query
        jobs, _warnings = _run_coro(fetch_latest_jobs(query=q, remote_only=ctx.config.profile.preferred_remote))
        scored = apply_fast_match(ctx.config.profile, jobs)
        ctx.db.upsert_jobs(scored)
        top = ", ".join(f"#{i+1} {j.title} @ {j.company} ({j.match_score}%)" for i, j in enumerate(scored[:3]))
        return f"Found {len(scored)} jobs for '{q}'." + (f" Top: {top}" if top else "")

    if action == "jobs":
        jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
        if not jobs:
            return "No jobs cached yet. Try 'find jobs for me' or use the Jobs tab."
        lines = [f"#{i+1} {j.title} at {j.company} ({j.match_score}%)" for i, j in enumerate(jobs[:6])]
        return "Top loaded jobs:\n" + "\n".join(lines)

    if action in ("tracker", "pipeline", "analytics"):
        a = ctx.db.get_analytics()
        return (
            f"Analytics: {a['total_jobs']} cached jobs, {a['total_apps']} applications, "
            f"{a['interviews']} interviews, {a['response_rate_pct']}% response rate, "
            f"{a['avg_applied_match_score']}% avg match."
        )

    if action == "interview":
        jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
        if not jobs:
            return "No jobs loaded yet. Search jobs first, then run interview prep."
        idx = (int(act.arg) - 1) if act.arg.isdigit() else 0
        job = jobs[max(0, min(idx, len(jobs) - 1))]
        prep = _run_coro(generate_interview_prep(ctx.config.profile, job, ctx.llm))
        ctx.db.save_interview_session(job.id, job.title, job.company, prep)
        qs = "\n".join(f"- {q}" for q in prep["technical_questions"][:3])
        return f"Interview prep for {job.title} @ {job.company}:\nPitch: {prep['pitch']}\nTechnical:\n{qs}"

    if action in ("keys", "smtp", "profile"):
        return f"Open the Settings tab above to configure your {action.upper()} settings directly."

    if action in ("apply", "bulk", "custom_apply", "validate"):
        return "Open the Jobs tab and click 'Prepare & Review Email' on any role to tailor your PDF, edit the email, and send safely."

    if act.reply:
        return act.reply

    return (
        "I can help you search jobs ('find jobs for me'), generate resumes ('generate resume'), "
        "check analytics ('show analytics'), or prep for interviews. You can also configure AI keys in Settings."
    )


def dispatch_web_request(
    ctx: WebAppContext,
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
) -> Tuple[int, str, Any]:
    """Pure request dispatcher shared by HTTP handler and in-process tests."""
    parsed = urlparse(path)
    clean_path = parsed.path

    try:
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
                return 200, "application/json; charset=utf-8", ctx.db.get_chat_history(limit=40)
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
            if clean_path == "/api/sent-mails":
                apps = ctx.db.list_applications()
                sent_items = [
                    {
                        "id": a.id,
                        "job_title": a.job_title,
                        "company": a.company,
                        "to_email": a.apply_email,
                        "status": a.status,
                        "body": a.cover_letter,
                        "notes": a.notes,
                        "resume_file": Path(a.resume_path).name if a.resume_path else "",
                        "updated_at": a.updated_at,
                    }
                    for a in apps
                ]
                return 200, "application/json; charset=utf-8", sent_items
            if clean_path == "/api/resumes":
                res_dir = get_resumes_dir()
                files = sorted(res_dir.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
                out = [
                    {
                        "name": f.name,
                        "size_kb": round(f.stat().st_size / 1024, 1),
                        "updated_at": f.stat().st_mtime,
                    }
                    for f in files
                ]
                return 200, "application/json; charset=utf-8", out
            if clean_path == "/api/resumes/download":
                qs = parse_qs(parsed.query)
                fname = unquote((qs.get("file") or [""])[0])
                safe_name = Path(fname).name
                target = get_resumes_dir() / safe_name
                if not safe_name or not target.exists() or target.suffix.lower() != ".pdf":
                    return 404, "application/json; charset=utf-8", {"error": "PDF not found"}
                return 200, "application/pdf", target.read_bytes()
            if clean_path == "/api/resumes/content":
                qs = parse_qs(parsed.query)
                fname = unquote((qs.get("file") or [""])[0])
                safe_name = Path(fname).name
                pdf_target = get_resumes_dir() / safe_name
                md_target = pdf_target.with_suffix(".md")
                if md_target.exists():
                    return 200, "application/json; charset=utf-8", {"markdown": md_target.read_text(encoding="utf-8")}
                return 404, "application/json; charset=utf-8", {"error": "Resume markdown not found"}
            if clean_path == "/api/settings":
                prov = ctx.config.llm.provider
                p = ctx.config.profile
                missing: List[str] = []
                pts = 0
                if p.full_name.strip():
                    pts += 20
                else:
                    missing.append("full_name")
                if p.email.strip():
                    pts += 20
                else:
                    missing.append("email")
                if len(p.skills) >= 3:
                    pts += 20
                else:
                    missing.append("skills (3+)")
                if p.summary.strip():
                    pts += 20
                else:
                    missing.append("summary")
                if p.experience_text.strip() or p.phone.strip() or p.github_url.strip() or p.linkedin_url.strip():
                    pts += 20
                else:
                    missing.append("experience or links")
                return 200, "application/json; charset=utf-8", {
                    "llm": {
                        "provider": prov,
                        "model": ctx.config.active_model(prov),
                        "key_masked": mask_secret(ctx.config.active_api_key(prov)),
                        "ready": ctx.llm.is_ready(),
                    },
                    "smtp": {
                        "host": ctx.config.smtp.host,
                        "port": ctx.config.smtp.port,
                        "username": ctx.config.smtp.username,
                        "dry_run": ctx.config.smtp.dry_run,
                    },
                    "profile": p.to_dict(),
                    "profile_score": pts,
                    "profile_missing": missing,
                }
            return 404, "application/json; charset=utf-8", {"error": "Not found"}

        if method == "POST":
            data = body or {}
            ai_exempt = {
                "/api/settings/llm",
                "/api/settings/llm/test",
                "/api/settings/smtp",
                "/api/settings/smtp/test",
                "/api/settings/profile",
            }
            if clean_path not in ai_exempt and not ctx.llm.is_ready():
                return 403, "application/json; charset=utf-8", {
                    "error": "AI provider setup is mandatory. Configure your API key or select Ollama in Settings."
                }
            if clean_path == "/api/applications/status":
                app_id = int(data.get("id", 0))
                status = str(data.get("status", "")).strip()
                if app_id and status:
                    ctx.db.update_application_status(app_id, status)
                    return 200, "application/json; charset=utf-8", {"ok": True}
                return 400, "application/json; charset=utf-8", {"error": "id and status required"}

            if clean_path == "/api/search":
                q = str(data.get("query", "python")).strip() or "python"
                jobs, warnings = _run_coro(fetch_latest_jobs(query=q, remote_only=ctx.config.profile.preferred_remote))
                scored = apply_fast_match(ctx.config.profile, jobs)
                ctx.db.upsert_jobs(scored)
                return 200, "application/json; charset=utf-8", {"count": len(scored), "warnings": warnings}

            if clean_path == "/api/jobs/prune-no-email":
                with ctx.db._lock:
                    cur = ctx.db._conn.execute("DELETE FROM jobs WHERE COALESCE(TRIM(apply_email), '') = ''")
                    ctx.db._conn.commit()
                    removed = int(cur.rowcount or 0)
                return 200, "application/json; charset=utf-8", {"ok": True, "removed": removed}

            if clean_path == "/api/for-me":
                jobs, warnings = _run_coro(fetch_jobs_for_profile(ctx.config.profile))
                scored = apply_fast_match(ctx.config.profile, jobs)
                ctx.db.upsert_jobs(scored)
                return 200, "application/json; charset=utf-8", {"count": len(scored), "warnings": warnings}

            if clean_path == "/api/jobs/prune-no-email":
                with ctx.db._lock:
                    cur = ctx.db._conn.execute("DELETE FROM jobs WHERE COALESCE(TRIM(apply_email), '') = ''")
                    ctx.db._conn.commit()
                    removed = int(cur.rowcount or 0)
                return 200, "application/json; charset=utf-8", {"ok": True, "removed": removed}

            if clean_path == "/api/chat":
                msg = str(data.get("message", "")).strip()
                if not msg:
                    return 400, "application/json; charset=utf-8", {"error": "Empty message"}
                ctx.db.add_chat_message("user", msg)
                jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
                hist = ctx.db.get_chat_history(limit=12)
                act = _run_coro(route_chat_message(msg, ctx.llm, profile=ctx.config.profile, jobs=jobs, history=hist))
                reply_text = _execute_chat_action(ctx, msg, act)
                ctx.db.add_chat_message("assistant", reply_text, action=act.action)
                return 200, "application/json; charset=utf-8", {
                    "action": act.action,
                    "reply": reply_text,
                    "suggestions": act.suggestions,
                }

            if clean_path == "/api/resumes/generate":
                jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
                job: Optional[JobListing] = None
                if data.get("job_index"):
                    idx = int(data["job_index"]) - 1
                    if 0 <= idx < len(jobs):
                        job = jobs[idx]
                md = _run_coro(generate_tailored_resume_markdown(ctx.config.profile, job, ctx.llm))
                pdf_path = save_resume_bundle(
                    md,
                    candidate_name=ctx.config.profile.full_name or "candidate",
                    company=job.company if job else "general",
                    role=job.title if job else "resume",
                )
                return 200, "application/json; charset=utf-8", {"ok": True, "file": pdf_path.name, "path": str(pdf_path)}

            if clean_path == "/api/resumes/save":
                fname = Path(str(data.get("file", ""))).name
                md_text = sanitize_human_text(str(data.get("markdown", "")).strip())
                if not fname or not md_text:
                    return 400, "application/json; charset=utf-8", {"error": "file and markdown required"}
                pdf_target = get_resumes_dir() / fname
                pdf_target.with_suffix(".md").write_text(md_text, encoding="utf-8")
                export_markdown_to_pdf(md_text, pdf_target)
                return 200, "application/json; charset=utf-8", {"ok": True, "file": fname}

            if clean_path == "/api/resumes/improve":
                md_text = str(data.get("markdown", "")).strip()
                instr = str(data.get("instruction", "Make bullets concise and concrete")).strip()
                if not ctx.llm.is_ready():
                    return 400, "application/json; charset=utf-8", {
                        "error": "AI provider not configured. Add an API key or select Ollama in Settings first."
                    }
                prompt = (
                    f"Improve this Markdown resume per the instruction.\nInstruction: {instr}\n"
                    f"Rules: Keep exact Markdown structure (# Name, *Headline*, ## SECTION, ### Entry | Dates). "
                    f"Never invent fake companies/degrees. No em dashes.\n\n{md_text}"
                )
                improved = _run_coro(ctx.llm.complete(prompt, system_prompt="Senior resume editor. Output Markdown only."))
                return 200, "application/json; charset=utf-8", {"markdown": sanitize_human_text(improved)}

            if clean_path == "/api/jobs/ai-match":
                idx = max(1, int(data.get("job_index", 1))) - 1
                jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
                if idx >= len(jobs):
                    return 404, "application/json; charset=utf-8", {"error": "Job not found"}
                job = jobs[idx]
                res = _run_coro(compute_ai_match(ctx.config.profile, job, ctx.llm))
                job.match_score = res.score
                job.matched_skills = res.matched_skills
                job.missing_skills = res.missing_skills
                job.ai_notes = f"{res.summary} {res.tailored_pitch}".strip()
                ctx.db.upsert_jobs([job])
                return 200, "application/json; charset=utf-8", {
                    "score": res.score,
                    "summary": res.summary,
                    "tailored_pitch": res.tailored_pitch,
                    "used_llm": res.used_llm,
                }

            if clean_path == "/api/apply/rewrite":
                idx = max(1, int(data.get("job_index", 1))) - 1
                jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
                if idx >= len(jobs):
                    return 404, "application/json; charset=utf-8", {"error": "Job not found"}
                if not ctx.llm.is_ready():
                    return 400, "application/json; charset=utf-8", {
                        "error": "AI provider not configured. Configure it in Settings to use AI Rewrite."
                    }
                job = jobs[idx]
                cur_body = str(data.get("body", ""))
                instr = str(data.get("instruction", "Make it concise and high-signal"))
                prompt = (
                    f"Rewrite this application email for {job.title} at {job.company}.\n"
                    f"Candidate: {ctx.config.profile.full_name} ({ctx.config.profile.email})\n"
                    f"Instruction: {instr}\nRules: Never use placeholders or em dashes.\n\n{cur_body}"
                )
                rewritten = _run_coro(ctx.llm.complete(prompt))
                return 200, "application/json; charset=utf-8", {"body": sanitize_human_text(rewritten)}

            if clean_path == "/api/apply/prepare":
                idx = max(1, int(data.get("job_index", 1))) - 1
                jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
                if idx >= len(jobs):
                    return 404, "application/json; charset=utf-8", {"error": "Job not found"}
                job = jobs[idx]
                md = _run_coro(generate_tailored_resume_markdown(ctx.config.profile, job, ctx.llm))
                pdf_path = save_resume_bundle(
                    md,
                    candidate_name=ctx.config.profile.full_name or "candidate",
                    company=job.company,
                    role=job.title,
                )
                cover = _run_coro(generate_cover_letter(ctx.config.profile, job, ctx.llm))
                cand = ctx.config.profile.full_name.strip()
                subject = f"Application for {job.title} - {cand}" if cand else f"Application for {job.title}"
                report = validate_application(
                    profile=ctx.config.profile,
                    job=job,
                    resume_md=md,
                    cover_letter=cover,
                    subject=subject,
                    to_email=job.apply_email or "web@apply.local",
                    pdf_path=pdf_path,
                )
                return 200, "application/json; charset=utf-8", {
                    "job_title": job.title,
                    "company": job.company,
                    "to_email": job.apply_email,
                    "subject": subject,
                    "body": cover,
                    "pdf_path": str(pdf_path),
                    "pdf_file": pdf_path.name,
                    "score": report.total_score,
                    "passed": report.passed,
                }

            if clean_path == "/api/apply/send":
                idx = max(1, int(data.get("job_index", 1))) - 1
                jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
                if idx >= len(jobs):
                    return 404, "application/json; charset=utf-8", {"error": "Job not found"}
                job = jobs[idx]
                to_email = str(data.get("to_email", "")).strip()
                subject = str(data.get("subject", "")).strip()
                ebody = str(data.get("body", "")).strip()
                pdf_path = Path(str(data.get("pdf_path", "")))
                placeholders = find_placeholders(f"{subject}\n{ebody}")
                if placeholders:
                    return 400, "application/json; charset=utf-8", {
                        "error": f"Placeholders found: {', '.join(placeholders[:4])}"
                    }
                dup = ctx.db.has_applied(job_id=job.id, apply_email=to_email, company=job.company, title=job.title)
                if dup:
                    return 400, "application/json; charset=utf-8", {
                        "error": f"Already applied to {job.title} @ {job.company} ({dup.status})"
                    }
                if to_email:
                    ok, msg = send_application_email(
                        smtp_cfg=ctx.config.smtp,
                        to_email=to_email,
                        subject=subject,
                        body=ebody,
                        attachment_path=pdf_path if pdf_path.exists() else None,
                        candidate_name=ctx.config.profile.full_name,
                        candidate_email=ctx.config.profile.email,
                    )
                    if not ok:
                        return 400, "application/json; charset=utf-8", {"error": msg}
                    status = "Dry-Run" if ctx.config.smtp.dry_run else "Emailed"
                else:
                    msg = "Saved to tracker (no recipient email)."
                    status = "Saved"
                ctx.db.record_application(
                    ApplicationRecord(
                        job_id=job.id,
                        job_title=job.title,
                        company=job.company,
                        apply_email=to_email,
                        apply_url=job.url,
                        match_score=job.match_score,
                        status=status,
                        resume_path=str(pdf_path),
                        cover_letter=ebody,
                        notes=msg,
                    )
                )
                return 200, "application/json; charset=utf-8", {"ok": True, "message": msg}

            if clean_path == "/api/apply/mailto":
                idx = max(1, int(data.get("job_index", 1))) - 1
                jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
                if idx >= len(jobs):
                    return 404, "application/json; charset=utf-8", {"error": "Job not found"}
                job = jobs[idx]
                to_email = str(data.get("to_email", "")).strip()
                subject = str(data.get("subject", "")).strip()
                ebody = str(data.get("body", "")).strip()
                pdf_path = Path(str(data.get("pdf_path", "")))
                mode = str(data.get("mode", "mailto")).lower()
                ok_url, url_or_err = (
                    build_gmail_compose_url(to_email, subject, ebody)
                    if mode == "gmail"
                    else build_mailto_url(to_email, subject, ebody)
                )
                if not ok_url:
                    return 400, "application/json; charset=utf-8", {"error": url_or_err}
                ctx.db.record_application(
                    ApplicationRecord(
                        job_id=job.id,
                        job_title=job.title,
                        company=job.company,
                        apply_email=to_email,
                        apply_url=job.url,
                        match_score=job.match_score,
                        status="Mailto",
                        resume_path=str(pdf_path),
                        cover_letter=ebody,
                        notes=f"Opened {mode} draft; attach {pdf_path.name}",
                    )
                )
                return 200, "application/json; charset=utf-8", {"ok": True, "url": url_or_err}

            if clean_path == "/api/bulk/prepare":
                indices = data.get("job_indices") or []
                jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
                if not indices:
                    selected_pairs = [(i + 1, j) for i, j in enumerate(jobs) if j.match_score >= 70][:10]
                else:
                    selected_pairs = [(int(i), jobs[int(i) - 1]) for i in indices if str(i).isdigit() and 1 <= int(i) <= len(jobs)]
                prepared: List[Dict[str, Any]] = []
                for idx, job in selected_pairs:
                    dup = ctx.db.has_applied(job_id=job.id, apply_email=job.apply_email, company=job.company, title=job.title)
                    if dup:
                        prepared.append({
                            "job_index": idx,
                            "job_title": job.title,
                            "company": job.company,
                            "to_email": job.apply_email,
                            "subject": "",
                            "body": "",
                            "pdf_path": "",
                            "pdf_file": "",
                            "score": 0,
                            "passed": False,
                            "duplicate": f"Already {dup.status}",
                        })
                        continue
                    md = _run_coro(generate_tailored_resume_markdown(ctx.config.profile, job, ctx.llm))
                    pdf_path = save_resume_bundle(
                        md,
                        candidate_name=ctx.config.profile.full_name or "candidate",
                        company=job.company,
                        role=job.title,
                    )
                    cover = _run_coro(generate_cover_letter(ctx.config.profile, job, ctx.llm))
                    cand = ctx.config.profile.full_name.strip()
                    subject = f"Application for {job.title} - {cand}" if cand else f"Application for {job.title}"
                    report = validate_application(
                        profile=ctx.config.profile,
                        job=job,
                        resume_md=md,
                        cover_letter=cover,
                        subject=subject,
                        to_email=job.apply_email or "web@apply.local",
                        pdf_path=pdf_path,
                    )
                    prepared.append({
                        "job_index": idx,
                        "job_title": job.title,
                        "company": job.company,
                        "to_email": job.apply_email,
                        "subject": subject,
                        "body": cover,
                        "pdf_path": str(pdf_path),
                        "pdf_file": pdf_path.name,
                        "score": report.total_score,
                        "passed": report.passed,
                        "duplicate": "",
                    })
                return 200, "application/json; charset=utf-8", {"items": prepared}

            if clean_path == "/api/bulk/send":
                items = data.get("items") or []
                jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
                results: List[Dict[str, Any]] = []
                for item in items:
                    idx = int(item.get("job_index", 0)) - 1
                    if not (0 <= idx < len(jobs)):
                        continue
                    job = jobs[idx]
                    to_email = str(item.get("to_email", "")).strip()
                    subject = str(item.get("subject", "")).strip()
                    ebody = str(item.get("body", "")).strip()
                    pdf_path = Path(str(item.get("pdf_path", "")))
                    if find_placeholders(f"{subject}\n{ebody}"):
                        results.append({"company": job.company, "ok": False, "message": "Blocked (placeholders)"})
                        continue
                    if to_email:
                        ok, msg = send_application_email(
                            smtp_cfg=ctx.config.smtp,
                            to_email=to_email,
                            subject=subject,
                            body=ebody,
                            attachment_path=pdf_path if pdf_path.exists() else None,
                            candidate_name=ctx.config.profile.full_name,
                            candidate_email=ctx.config.profile.email,
                        )
                        status = ("Dry-Run" if ctx.config.smtp.dry_run else "Emailed") if ok else "Failed"
                    else:
                        ok, msg = True, "Saved to tracker (no email)."
                        status = "Saved"
                    if ok:
                        ctx.db.record_application(
                            ApplicationRecord(
                                job_id=job.id,
                                job_title=job.title,
                                company=job.company,
                                apply_email=to_email,
                                apply_url=job.url,
                                match_score=job.match_score,
                                status=status,
                                resume_path=str(pdf_path),
                                cover_letter=ebody,
                                notes=msg,
                            )
                        )
                    results.append({"company": job.company, "ok": ok, "message": msg})
                return 200, "application/json; charset=utf-8", {"results": results}

            if clean_path == "/api/interview":
                idx = max(1, int(data.get("job_index", 1))) - 1
                jobs = apply_fast_match(ctx.config.profile, ctx.db.list_jobs())
                if idx >= len(jobs):
                    return 404, "application/json; charset=utf-8", {"error": "No jobs loaded. Search jobs first."}
                job = jobs[idx]
                prep = _run_coro(generate_interview_prep(ctx.config.profile, job, ctx.llm))
                ctx.db.save_interview_session(job.id, job.title, job.company, prep)
                return 200, "application/json; charset=utf-8", prep

            if clean_path == "/api/followups/send":
                app_id = int(data.get("app_id", 0))
                apps = [a for a in ctx.db.list_applications() if a.id == app_id]
                if not apps:
                    return 404, "application/json; charset=utf-8", {"error": "Application not found"}
                app = apps[0]
                subj, fbody = _run_coro(draft_followup_email(ctx.config.profile, app, ctx.llm))
                ok, message = send_followup_email(ctx.config.smtp, app, subj, fbody, ctx.config.profile, ctx.db)
                return (200 if ok else 400), "application/json; charset=utf-8", {"ok": ok, "message": message}

            if clean_path == "/api/settings/llm":
                prov = str(data.get("provider", ctx.config.llm.provider)).strip().lower()
                ctx.config.llm.provider = prov
                model = str(data.get("model", "")).strip()
                if model:
                    ctx.config.llm.models[prov] = model
                elif prov not in ctx.config.llm.models:
                    ctx.config.llm.models[prov] = PROVIDER_DEFAULTS.get(prov, "gpt-4o-mini")
                key = str(data.get("api_key", "")).strip()
                if key:
                    ctx.config.llm.api_keys[prov] = key
                ctx.config.save()
                ctx.llm = LLMClient(ctx.config)
                return 200, "application/json; charset=utf-8", {"ok": True, "message": f"Saved AI provider ({prov})."}

            if clean_path == "/api/settings/llm/test":
                ok, msg = _run_coro(ctx.llm.test_connection())
                return (200 if ok else 400), "application/json; charset=utf-8", {"ok": ok, "message": msg}

            if clean_path == "/api/settings/smtp":
                ctx.config.smtp.host = str(data.get("host", ctx.config.smtp.host)).strip()
                ctx.config.smtp.port = int(data.get("port", ctx.config.smtp.port))
                ctx.config.smtp.username = str(data.get("username", ctx.config.smtp.username)).strip()
                pw = str(data.get("password", "")).strip()
                if pw:
                    ctx.config.smtp.password = pw
                ctx.config.smtp.dry_run = bool(data.get("dry_run", ctx.config.smtp.dry_run))
                ctx.config.save()
                return 200, "application/json; charset=utf-8", {"ok": True, "message": "Saved SMTP settings."}

            if clean_path == "/api/settings/smtp/test":
                ok, msg = test_smtp_connection(ctx.config.smtp)
                return (200 if ok else 400), "application/json; charset=utf-8", {"ok": ok, "message": msg}

            if clean_path == "/api/settings/profile":
                p = ctx.config.profile
                p.full_name = str(data.get("full_name", p.full_name)).strip()
                p.email = str(data.get("email", p.email)).strip()
                p.location = str(data.get("location", p.location)).strip() or "Remote"
                p.headline = str(data.get("headline", p.headline)).strip()
                p.experience_years = max(0, int(data.get("experience_years", p.experience_years)))
                p.min_salary = max(0, int(data.get("min_salary", p.min_salary)))
                if "preferred_remote" in data:
                    p.preferred_remote = bool(data["preferred_remote"])
                if isinstance(data.get("skills"), list):
                    p.skills = [str(s).strip() for s in data["skills"] if str(s).strip()]
                p.summary = str(data.get("summary", p.summary)).strip()
                ctx.config.save()
                jobs = ctx.db.list_jobs()
                if jobs:
                    ctx.db.upsert_jobs(apply_fast_match(p, jobs))
                return 200, "application/json; charset=utf-8", {"ok": True, "message": "Saved candidate profile and re-scored jobs."}

            if clean_path == "/api/data/clear":
                scope = str(data.get("scope", "")).strip().lower()
                if scope == "jobs":
                    n = ctx.db.clear_jobs()
                    return 200, "application/json; charset=utf-8", {"ok": True, "message": f"Cleared {n} cached jobs."}
                if scope == "applications":
                    n = ctx.db.clear_applications()
                    return 200, "application/json; charset=utf-8", {"ok": True, "message": f"Cleared {n} applications."}
                if scope == "chat":
                    ctx.db.clear_chat_history()
                    return 200, "application/json; charset=utf-8", {"ok": True, "message": "Cleared chat history."}
                if scope == "resumes":
                    cnt = 0
                    for f in get_resumes_dir().glob("*"):
                        if f.is_file() and f.suffix.lower() in (".pdf", ".md"):
                            f.unlink()
                            cnt += 1
                    return 200, "application/json; charset=utf-8", {"ok": True, "message": f"Removed {cnt} resume files."}
                if scope == "outbox":
                    cnt = 0
                    for f in get_outbox_dir().glob("*.eml"):
                        f.unlink()
                        cnt += 1
                    return 200, "application/json; charset=utf-8", {"ok": True, "message": f"Removed {cnt} outbox previews."}
                if scope == "all":
                    ctx.db.clear_all_data()
                    for f in get_resumes_dir().glob("*"):
                        if f.is_file() and f.suffix.lower() in (".pdf", ".md"):
                            f.unlink()
                    for f in get_outbox_dir().glob("*.eml"):
                        f.unlink()
                    return 200, "application/json; charset=utf-8", {"ok": True, "message": "Fresh start complete: cleared all jobs, applications, chat, resumes, and outbox."}
                return 400, "application/json; charset=utf-8", {"error": "Invalid clear scope."}

            if clean_path == "/api/settings/profile/autofill":
                raw_text = str(data.get("resume_text", "")).strip()
                if not raw_text:
                    return 400, "application/json; charset=utf-8", {"error": "Paste resume text first."}
                parsed_prof = _run_coro(parse_resume_to_profile(raw_text, ctx.llm))
                ctx.config.profile = parsed_prof
                ctx.config.save()
                jobs = ctx.db.list_jobs()
                if jobs:
                    ctx.db.upsert_jobs(apply_fast_match(parsed_prof, jobs))
                return 200, "application/json; charset=utf-8", {
                    "ok": True,
                    "message": f"Auto-filled profile for {parsed_prof.full_name or 'Candidate'} ({len(parsed_prof.skills)} skills).",
                }

            if clean_path == "/api/settings/profile/improve":
                if not ctx.llm.is_ready():
                    return 400, "application/json; charset=utf-8", {
                        "error": "AI provider not configured. Add an API key or select Ollama in Settings first."
                    }
                p = ctx.config.profile
                cur_sum = str(data.get("summary", p.summary))
                prompt = (
                    f"Write a crisp 2-3 sentence plain-English resume summary for {p.full_name or 'the candidate'}, "
                    f"{p.headline or 'Software Engineer'} with {p.experience_years} years in {', '.join(p.skills[:10])}. "
                    f"No em dashes, no buzzwords.\nCurrent draft: {cur_sum}"
                )
                improved = _run_coro(ctx.llm.complete(prompt))
                return 200, "application/json; charset=utf-8", {"summary": sanitize_human_text(improved)}

            return 404, "application/json; charset=utf-8", {"error": "Not found"}

        return 405, "application/json; charset=utf-8", {"error": "Method not allowed"}
    except Exception as exc:
        logger.error(f"Web API error on {method} {clean_path}: {exc}", exc_info=True)
        return 500, "application/json; charset=utf-8", {"error": str(exc)}


def _make_handler(ctx: WebAppContext):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            logger.info(format % args)

        def _send_response(self, status: int, content_type: str, payload: Any) -> None:
            if isinstance(payload, bytes):
                raw = payload
            elif isinstance(payload, str):
                raw = payload.encode("utf-8")
            else:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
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
