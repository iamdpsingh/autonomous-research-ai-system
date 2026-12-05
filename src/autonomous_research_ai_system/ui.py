"""Self-contained, offline-capable Research Workbench HTML/CSS/JS UI."""

from __future__ import annotations

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Autonomous Research AI System — Component 83 Workbench</title>
<style>
  :root {
    --bg: #090d16;
    --bg-elev: #0f1624;
    --panel: #131c2e;
    --panel-2: #19243a;
    --border: #253451;
    --border-hi: #354b75;
    --text: #e6edf7;
    --muted: #8fa3c4;
    --dim: #62779b;
    --accent: #38bdf8;
    --accent-2: #818cf8;
    --ok: #34d399;
    --warn: #fbbf24;
    --bad: #fb7185;
    --info: #60a5fa;
    --mono: 'SFMono-Regular', ui-monospace, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Inter, sans-serif;
    --radius: 10px;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: radial-gradient(circle at top right, #121d33 0%, var(--bg) 52%);
    color: var(--text);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.45;
    min-height: 100vh;
  }
  code, pre, .mono { font-family: var(--mono); }
  a { color: var(--accent); text-decoration: none; }
  .shell {
    max-width: 1520px;
    margin: 0 auto;
    padding: 16px 20px 36px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .topbar {
    background: linear-gradient(135deg, rgba(19, 28, 46, 0.96), rgba(15, 22, 36, 0.96));
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 18px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .brand-mark {
    width: 36px; height: 36px;
    border-radius: 8px;
    background: linear-gradient(135deg, #0ea5e9, #6366f1);
    display: grid; place-items: center;
    font-family: var(--mono);
    font-weight: 700;
    font-size: 14px;
    color: #06101f;
    box-shadow: 0 0 18px rgba(56, 189, 248, 0.25);
  }
  .brand-title { font-size: 16px; font-weight: 700; letter-spacing: 0.01em; }
  .brand-sub { font-size: 12px; color: var(--muted); }
  .health-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    font-size: 12px;
    font-family: var(--mono);
    color: var(--text);
  }
  .dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--dim);
    display: inline-block;
  }
  .dot.ok { background: var(--ok); box-shadow: 0 0 8px rgba(52, 211, 153, 0.65); }
  .dot.warn { background: var(--warn); box-shadow: 0 0 8px rgba(251, 191, 36, 0.65); }
  .dot.bad { background: var(--bad); box-shadow: 0 0 8px rgba(251, 113, 133, 0.65); }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 16px;
  }
  .card-hd {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
  }
  .card-title {
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--accent);
    font-family: var(--mono);
  }
  .auth-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .auth-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    flex: 1;
  }
  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
    gap: 8px;
  }
  .metric-box {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
  }
  .metric-lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .metric-val { font-size: 18px; font-weight: 700; font-family: var(--mono); margin-top: 2px; }

  .layout-main {
    display: grid;
    grid-template-columns: 420px 1fr;
    gap: 14px;
    align-items: start;
  }
  @media (max-width: 1120px) {
    .layout-main { grid-template-columns: 1fr; }
  }
  .col-stack { display: flex; flex-direction: column; gap: 14px; }

  label {
    display: block;
    font-size: 11px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
  }
  input, select, textarea {
    width: 100%;
    background: var(--bg-elev);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
    font-family: var(--sans);
    font-size: 13px;
    outline: none;
    transition: border-color 0.15s;
  }
  textarea, input.mono-in { font-family: var(--mono); font-size: 12px; }
  input:focus, select:focus, textarea:focus { border-color: var(--accent); }
  .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .row-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
  .field { margin-bottom: 10px; }
  .btn-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }

  button {
    cursor: pointer;
    border: 1px solid var(--border-hi);
    background: var(--panel-2);
    color: var(--text);
    border-radius: 7px;
    padding: 7px 12px;
    font-size: 12px;
    font-weight: 600;
    font-family: var(--sans);
    transition: background 0.15s, border-color 0.15s, transform 0.05s;
  }
  button:hover { background: #22304d; border-color: var(--accent); }
  button:active { transform: translateY(1px); }
  button.primary {
    background: linear-gradient(135deg, #0284c7, #4f46e5);
    border-color: #38bdf8;
    color: #fff;
  }
  button.primary:hover { filter: brightness(1.08); }
  button.ok { background: rgba(16, 185, 129, 0.16); border-color: var(--ok); color: var(--ok); }
  button.warn {
    background: rgba(245, 158, 11, 0.16); border-color: var(--warn); color: var(--warn);
  }
  button.danger {
    background: rgba(244, 63, 94, 0.16); border-color: var(--bad); color: var(--bad);
  }
  button.sm { padding: 4px 8px; font-size: 11px; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }

  .badge {
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    font-family: var(--mono);
    border: 1px solid var(--border);
    background: var(--bg-elev);
    color: var(--muted);
  }
  .badge.completed, .badge.supported, .badge.passed, .badge.ok, .badge.done {
    color: var(--ok); border-color: rgba(52, 211, 153, 0.45);
    background: rgba(52, 211, 153, 0.1);
  }
  .badge.falsified, .badge.verification_failed, .badge.failed, .badge.bad,
  .badge.contradicting, .badge.cancelled {
    color: var(--bad); border-color: rgba(251, 113, 133, 0.45);
    background: rgba(251, 113, 133, 0.1);
  }
  .badge.awaiting_review, .badge.paused_checkpoint, .badge.inconclusive, .badge.warn {
    color: var(--warn); border-color: rgba(251, 191, 36, 0.45);
    background: rgba(251, 191, 36, 0.1);
  }
  .badge.running, .badge.submitted, .badge.info {
    color: var(--info); border-color: rgba(96, 165, 250, 0.45);
    background: rgba(96, 165, 250, 0.1);
  }

  .job-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
    max-height: 440px;
    overflow-y: auto;
  }
  .job-item {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  .job-item:hover { border-color: var(--border-hi); background: #141e31; }
  .job-item.active {
    border-color: var(--accent);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.3);
    background: #152138;
  }
  .job-item-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 4px;
  }
  .job-q {
    font-size: 13px;
    font-weight: 600;
    color: var(--text);
    overflow: hidden;
    text-overflow: ellipsis;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
  }
  .job-meta {
    margin-top: 6px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 11px;
    color: var(--muted);
    font-family: var(--mono);
  }

  .dag-waves {
    display: flex;
    gap: 10px;
    overflow-x: auto;
    padding-bottom: 6px;
  }
  .dag-wave {
    min-width: 210px;
    flex: 1;
    background: var(--bg-elev);
    border: 1px dashed var(--border);
    border-radius: 8px;
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .dag-wave-title {
    font-size: 11px;
    color: var(--dim);
    font-family: var(--mono);
    text-transform: uppercase;
  }
  .dag-node {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
  }
  .dag-node.done { border-left: 3px solid var(--ok); }
  .dag-node.pending { border-left: 3px solid var(--dim); }
  .dag-node.failed { border-left: 3px solid var(--bad); }
  .dag-node-id { font-family: var(--mono); font-size: 12px; font-weight: 700; }
  .dag-node-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }

  .hyp-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 10px;
  }
  .hyp-card {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
  }
  .ci-wrap {
    margin: 10px 0;
    background: #0a101b;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px;
  }
  .ci-track {
    position: relative;
    height: 16px;
    background: #172236;
    border-radius: 4px;
    margin: 4px 0;
  }
  .ci-zero {
    position: absolute;
    top: 0; bottom: 0;
    width: 1px;
    background: rgba(255, 255, 255, 0.35);
  }
  .ci-bar {
    position: absolute;
    top: 5px; height: 6px;
    border-radius: 3px;
    background: var(--accent);
  }
  .ci-point {
    position: absolute;
    top: 3px; width: 10px; height: 10px;
    border-radius: 50%;
    background: var(--ok);
    border: 1px solid #06101f;
    transform: translateX(-50%);
  }

  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }
  th, td {
    text-align: left;
    padding: 7px 8px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }
  th {
    color: var(--muted);
    font-family: var(--mono);
    font-size: 11px;
    text-transform: uppercase;
  }
  .score-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 8px;
  }
  .score-item {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
  }
  .bar-bg {
    height: 6px; background: #1c2840; border-radius: 4px; margin-top: 6px; overflow: hidden;
  }
  .bar-fill { height: 100%; background: var(--ok); }
  .sse-log {
    background: #060a12;
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 10px;
    font-family: var(--mono);
    font-size: 11px;
    max-height: 210px;
    overflow-y: auto;
    white-space: pre-wrap;
    color: #b9c9e4;
  }
  .banner {
    padding: 8px 12px;
    border-radius: 7px;
    font-size: 12px;
    border: 1px solid var(--border);
    background: var(--bg-elev);
  }
  .banner.err {
    border-color: rgba(251, 113, 133, 0.55);
    background: rgba(251, 113, 133, 0.1);
    color: #fecdd3;
  }
  .banner.ok {
    border-color: rgba(52, 211, 153, 0.5);
    background: rgba(52, 211, 153, 0.1);
    color: #a7f3d0;
  }
  .hidden { display: none !important; }
  .modal-backdrop {
    position: fixed; inset: 0;
    background: rgba(4, 7, 14, 0.78);
    display: grid; place-items: center;
    padding: 20px;
    z-index: 50;
  }
  .modal {
    width: min(920px, 100%);
    max-height: 85vh;
    background: var(--panel);
    border: 1px solid var(--border-hi);
    border-radius: var(--radius);
    display: flex;
    flex-direction: column;
    padding: 16px;
    gap: 10px;
  }
  .modal pre {
    margin: 0;
    overflow: auto;
    background: #070b13;
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 12px;
    font-size: 12px;
    flex: 1;
  }
  .tabs { display: flex; gap: 6px; margin-bottom: 10px; }
  .tab-btn.active { border-color: var(--accent); color: var(--accent); background: #182640; }
  .chk-row {
    display: flex; align-items: center; gap: 8px;
    font-size: 12px; color: var(--text);
  }
  .chk-row input { width: auto; }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">R83</div>
      <div>
        <div class="brand-title">Autonomous Research AI System</div>
        <div class="brand-sub">
          Component 83 Workbench &middot; Traceable DAGs, Sandboxed Tools &amp; Independent Verifier
        </div>
      </div>
    </div>
    <div class="health-strip">
      <span class="pill" id="healthPill">
        <span class="dot" id="healthDot"></span>
        <span id="healthText">Health: checking...</span>
      </span>
      <span class="pill" id="auditPill">
        <span class="dot" id="auditDot"></span>
        <span id="auditText">HMAC Audit: unverified</span>
      </span>
      <button class="sm" id="btnVerifyAudit">Verify Audit Chain</button>
      <button class="sm" id="btnRefreshAll">Refresh All</button>
    </div>
  </header>

  <section class="card">
    <div class="auth-bar">
      <div class="auth-controls">
        <div style="min-width: 280px; flex: 1; max-width: 460px;">
          <label for="tokenInput">Bearer Token (sessionStorage)</label>
          <input id="tokenInput" class="mono-in" type="password"
            placeholder="Paste res_admin_... / res_rev_... / res_usr_... / res_view_..." />
        </div>
        <div class="btn-row" style="padding-top: 16px;">
          <button class="primary" id="btnConnect">Connect Token</button>
          <button id="btnToggleToken">Show</button>
          <button id="btnLogout">Logout</button>
          <span class="badge" id="roleBadge">unauthenticated</span>
        </div>
      </div>
      <div class="btn-row" id="rotateWrap" style="padding-top: 16px;">
        <select id="rotateRole" style="width: 130px;">
          <option value="viewer">viewer</option>
          <option value="researcher">researcher</option>
          <option value="reviewer">reviewer</option>
          <option value="admin">admin</option>
        </select>
        <button class="warn sm" id="btnRotateToken">Rotate Role Token</button>
      </div>
    </div>
    <div id="globalBanner" class="banner hidden" style="margin-top: 10px;"></div>
  </section>

  <section class="metrics-grid" id="metricsGrid">
    <div class="metric-box"><div class="metric-lbl">Total Jobs</div>
      <div class="metric-val" id="mTotalJobs">-</div></div>
    <div class="metric-box"><div class="metric-lbl">Completed</div>
      <div class="metric-val" id="mCompleted">-</div></div>
    <div class="metric-box"><div class="metric-lbl">Awaiting Review</div>
      <div class="metric-val" id="mReview">-</div></div>
    <div class="metric-box"><div class="metric-lbl">Failed</div>
      <div class="metric-val" id="mFailed">-</div></div>
    <div class="metric-box"><div class="metric-lbl">Tool Executions</div>
      <div class="metric-val" id="mTools">-</div></div>
    <div class="metric-box"><div class="metric-lbl">Avg Step (ms)</div>
      <div class="metric-val" id="mAvgMs">-</div></div>
    <div class="metric-box"><div class="metric-lbl">Audit Entries</div>
      <div class="metric-val" id="mAudit">-</div></div>
  </section>

  <div class="layout-main">
    <div class="col-stack">
      <section class="card">
        <div class="card-hd">
          <span class="card-title">Submit Research Job</span>
          <span class="badge info">POST /jobs</span>
        </div>

        <div class="field">
          <label for="fQuestion">Research Question (10-500 chars)</label>
          <textarea id="fQuestion" rows="2"
            placeholder="Does post-earnings drift yield positive out-of-sample excess returns?"
          >Does post-earnings drift yield positive out-of-sample excess returns?</textarea>
        </div>

        <div class="row-2 field">
          <div>
            <label for="fDomain">Domain</label>
            <select id="fDomain">
              <option value="quant_finance">quant_finance</option>
              <option value="scientific">scientific</option>
              <option value="software_engineering">software_engineering</option>
              <option value="cybersecurity">cybersecurity</option>
              <option value="general">general</option>
            </select>
          </div>
          <div>
            <label for="fProfile">Workflow Profile</label>
            <select id="fProfile">
              <option value="standard">standard (canonical 6-step)</option>
              <option value="deep">deep (parallel multi-branch)</option>
              <option value="multi_branch">multi_branch</option>
            </select>
          </div>
        </div>

        <div class="field">
          <label for="fTool">Primary Statistical / Sandbox Tool</label>
          <select id="fTool"></select>
          <div id="toolHint" style="font-size: 11px; color: var(--muted); margin-top: 4px;"></div>
        </div>

        <div class="tabs">
          <button type="button" class="sm tab-btn active" id="tabInline">Inline Source</button>
          <button type="button" class="sm tab-btn" id="tabPaths">Workspace Paths</button>
        </div>

        <div id="paneInline">
          <div class="btn-row" style="margin-bottom: 8px;">
            <span style="font-size: 11px; color: var(--muted);">Presets:</span>
            <button type="button" class="sm" data-preset="quant">Quant Alpha</button>
            <button type="button" class="sm" data-preset="null">Null / Falsified</button>
            <button type="button" class="sm" data-preset="latency">Latency Perf</button>
            <button type="button" class="sm" data-preset="anomaly">Cyber Anomaly</button>
          </div>
          <div class="row-2 field">
            <div>
              <label for="fSrcTitle">Source Title</label>
              <input id="fSrcTitle" value="earnings_drift_study.json" />
            </div>
            <div>
              <label for="fSrcStance">Declared Stance</label>
              <select id="fSrcStance">
                <option value="supporting">supporting</option>
                <option value="neutral">neutral</option>
                <option value="contradicting">contradicting</option>
              </select>
            </div>
          </div>
          <div class="field">
            <label for="fSrcContent">Source Content / Abstract</label>
            <textarea id="fSrcContent" rows="2"
            >Out-of-sample empirical spread series comparing treatment vs control.</textarea>
          </div>
          <div class="field">
            <label for="fSrcDataset">Dataset JSON Payload</label>
            <textarea id="fSrcDataset" rows="3"></textarea>
          </div>
        </div>

        <div id="panePaths" class="hidden">
          <div class="field">
            <label for="fWorkspacePaths">Workspace Relative Paths (one per line or comma)</label>
            <textarea id="fWorkspacePaths" rows="3"
              placeholder="factor_study.json&#10;macro_notes.md"></textarea>
          </div>
        </div>

        <details style="margin-bottom: 10px;">
          <summary style="cursor: pointer; font-size: 12px; color: var(--muted);">
            Execution Budgets &amp; Safety Controls
          </summary>
          <div class="row-3" style="margin-top: 8px;">
            <div><label for="bSteps">Max Steps</label>
              <input id="bSteps" type="number" value="12" min="1" max="50" /></div>
            <div><label for="bTools">Max Tools</label>
              <input id="bTools" type="number" value="6" min="1" max="50" /></div>
            <div><label for="bWall">Wall Secs</label>
              <input id="bWall" type="number" value="30" min="1" max="600" step="1" /></div>
            <div><label for="bSources">Max Sources</label>
              <input id="bSources" type="number" value="12" min="1" max="100" /></div>
            <div><label for="bTokens">Max Tokens</label>
              <input id="bTokens" type="number" value="100000" min="100" /></div>
            <div><label for="bCost">Max Cost $</label>
              <input id="bCost" type="number" value="1.0" step="0.1" min="0.01" /></div>
            <div><label for="bRetries">Max Retries</label>
              <input id="bRetries" type="number" value="2" min="0" max="10" /></div>
          </div>
        </details>

        <div class="field">
          <label class="chk-row">
            <input type="checkbox" id="fRequireReview" />
            Require Human Reviewer Checkpoint before final verification
          </label>
        </div>

        <div class="btn-row">
          <button class="primary" id="btnSubmit">Submit Job</button>
          <button class="ok" id="btnSubmitRun">Submit &amp; Run</button>
        </div>
      </section>

      <section class="card">
        <div class="card-hd">
          <span class="card-title">Research Jobs</span>
          <button class="sm" id="btnRefreshJobs">Refresh</button>
        </div>
        <div class="job-list" id="jobList">
          <div style="color: var(--muted); font-size: 12px;">
            Connect a Bearer token to list research jobs.
          </div>
        </div>
      </section>
    </div>

    <div class="col-stack">
      <section class="card" id="inspectorCard">
        <div class="card-hd">
          <div>
            <span class="card-title">Job Inspector</span>
            <span class="mono" id="inspJobId" style="margin-left: 8px; color: var(--muted);">
              none selected
            </span>
          </div>
          <div class="btn-row" id="inspActions">
            <button class="sm primary" id="btnRunJob" disabled>Run / Resume</button>
            <button class="sm ok" id="btnApproveJob" disabled>Approve Review</button>
            <button class="sm danger" id="btnCancelJob" disabled>Cancel</button>
            <button class="sm" id="btnStreamEvents" disabled>Stream SSE</button>
            <button class="sm" id="btnExportBundle" disabled>Export Bundle</button>
            <button class="sm" id="btnExportTrading" disabled>Export Trading</button>
          </div>
        </div>

        <div id="inspEmpty" style="color: var(--muted); padding: 18px 4px;">
          Select a job from the left list or submit a new research job to inspect DAG waves,
          SSE telemetry, hypotheses, citation provenance, and independent verification scorecards.
        </div>

        <div id="inspBody" class="hidden" style="display: flex; flex-direction: column; gap: 14px;">
          <div style="display: flex; flex-wrap: wrap; gap: 8px; align-items: center;">
            <span class="badge" id="inspStatus">-</span>
            <span class="badge" id="inspDomain">-</span>
            <span class="badge" id="inspProfile">-</span>
            <span class="badge" id="inspReviewBadge">review: -</span>
          </div>
          <div id="inspQuestion" style="font-size: 15px; font-weight: 600;"></div>

          <div>
            <label>Execution DAG Pipeline &amp; Step Telemetry</label>
            <div class="dag-waves" id="dagWaves"></div>
          </div>

          <div>
            <div style="display: flex; justify-content: space-between; align-items: center;">
              <label>SSE Event Stream (/jobs/{id}/events)</label>
              <span class="mono" id="sseState" style="font-size: 11px; color: var(--muted);">
                idle
              </span>
            </div>
            <div class="sse-log" id="sseLog">No events streamed yet.</div>
          </div>

          <div>
            <label>Hypotheses &amp; 95% Confidence Intervals</label>
            <div class="hyp-grid" id="hypGrid"></div>
          </div>

          <div class="card" style="background: var(--bg-elev); padding: 12px;">
            <div class="card-hd" style="margin-bottom: 8px;">
              <span class="card-title">Negative Results, Contradictions &amp; Uncertainty</span>
            </div>
            <div id="negSummary" style="font-size: 13px; margin-bottom: 6px;"></div>
            <div id="uncSummary" style="font-size: 12px; color: var(--muted);"></div>
          </div>

          <div>
            <label>Citation Provenance &amp; Injection Audit</label>
            <div style="overflow-x: auto;">
              <table>
                <thead>
                  <tr>
                    <th>Source ID</th>
                    <th>Title</th>
                    <th>Origin</th>
                    <th>Stance</th>
                    <th>SHA-256</th>
                    <th>Security</th>
                  </tr>
                </thead>
                <tbody id="citeTbody"></tbody>
              </table>
            </div>
          </div>

          <div class="card" style="background: var(--bg-elev); padding: 12px;">
            <div class="card-hd" style="margin-bottom: 8px;">
              <span class="card-title">Independent Verification Scorecard</span>
              <span class="badge" id="verBadge">pending</span>
            </div>
            <div id="verSummary" style="margin-bottom: 8px; font-size: 12px;"></div>
            <div class="score-grid" id="scoreGrid"></div>
            <div id="violationsBox" style="margin-top: 8px;"></div>
          </div>
        </div>
      </section>
    </div>
  </div>
</div>

<div class="modal-backdrop hidden" id="exportModal">
  <div class="modal">
    <div style="display: flex; justify-content: space-between; align-items: center;">
      <span class="card-title" id="exportModalTitle">Export JSON</span>
      <div class="btn-row">
        <button class="sm" id="btnCopyExport">Copy JSON</button>
        <button class="sm primary" id="btnDownloadExport">Download .json</button>
        <button class="sm" id="btnCloseExport">Close</button>
      </div>
    </div>
    <pre id="exportJsonPre"></pre>
  </div>
</div>

<script>
(function() {
  const TOKEN_KEY = "research_ai_bearer_token";
  const PRESETS = {
    quant: {
      title: "earnings_drift_study.json",
      stance: "supporting",
      content: "Out-of-sample earnings drift spread showing persistent positive alpha.",
      tool: "two_sample_ttest",
      domain: "quant_finance",
      question: "Does post-earnings drift yield positive out-of-sample excess returns?",
      dataset: {
        treatment: [0.024,0.021,0.026,0.022,0.025,0.023,0.027,0.024,0.022,0.026,
                    0.025,0.021,0.024,0.028,0.023,0.022,0.025,0.026,0.024,0.023,
                    0.025,0.027,0.022,0.024],
        control:   [0.003,0.002,0.004,0.001,0.003,0.002,0.004,0.003,0.002,0.003,
                    0.001,0.002,0.004,0.003,0.002,0.003,0.001,0.004,0.002,0.003,
                    0.002,0.003,0.004,0.002]
      }
    },
    null: {
      title: "null_calendar_noise.json",
      stance: "neutral",
      content: "Paired synthetic comparison showing zero excess gain over baseline.",
      tool: "two_sample_ttest",
      domain: "quant_finance",
      question: "Does random calendar noise predict excess portfolio returns?",
      dataset: {
        treatment: [0.005,0.007,0.003,0.005,0.007,0.003,0.005,0.007,0.003,0.005,
                    0.007,0.003,0.005,0.007,0.003,0.005,0.007,0.003,0.005,0.007,
                    0.003,0.005,0.007,0.003],
        control:   [0.005,0.007,0.003,0.005,0.007,0.003,0.005,0.007,0.003,0.005,
                    0.007,0.003,0.005,0.007,0.003,0.005,0.007,0.003,0.005,0.007,
                    0.003,0.005,0.007,0.003]
      }
    },
    latency: {
      title: "cache_latency_bench.json",
      stance: "supporting",
      content: "Candidate zero-copy serializer p50/p95/p99 latency benchmark vs baseline.",
      tool: "latency_percentile_eval",
      domain: "software_engineering",
      question: "Does zero-copy serialization reduce p95 API latency versus baseline?",
      dataset: {
        baseline_ms: [42,45,44,48,51,43,46,49,55,44,47,45,46,52,44,48,47,45,49,46,44,47,50,46],
        candidate_ms:[26,28,27,29,31,25,28,30,32,27,28,26,29,30,27,28,26,29,31,27,28,26,29,27]
      }
    },
    anomaly: {
      title: "egress_telemetry.json",
      stance: "supporting",
      content: "Outbound DNS packet rate telemetry with anomalous burst windows.",
      tool: "anomaly_zscore_scan",
      domain: "cybersecurity",
      question: "Does egress telemetry exhibit significant anomalous burst activity?",
      dataset: {
        observations: [12,11,13,12,10,12,14,11,13,12,11,12,95,112,13,12,11,108,12,11,13,12,11,12]
      }
    }
  };

  const state = {
    token: sessionStorage.getItem(TOKEN_KEY) || "",
    selectedJobId: null,
    tools: {},
    sourceMode: "inline",
    lastExportData: null,
    lastExportName: "export.json",
  };

  const $ = (id) => document.getElementById(id);

  function esc(v) {
    return String(v ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function inferRole(tok) {
    if (!tok) return "unauthenticated";
    if (tok.startsWith("res_admin_")) return "admin";
    if (tok.startsWith("res_rev_")) return "reviewer";
    if (tok.startsWith("res_usr_")) return "researcher";
    if (tok.startsWith("res_view_")) return "viewer";
    return "authenticated";
  }

  function showBanner(msg, kind = "ok") {
    const el = $("globalBanner");
    if (!msg) { el.classList.add("hidden"); return; }
    el.textContent = msg;
    el.className = "banner " + kind;
  }

  function updateAuthUI() {
    $("tokenInput").value = state.token;
    const role = inferRole(state.token);
    const badge = $("roleBadge");
    badge.textContent = role;
    badge.className = "badge " + (state.token ? "ok" : "");
    $("rotateWrap").classList.toggle("hidden", role !== "admin" && state.token !== "");
  }

  async function apiFetch(path, opts = {}) {
    const headers = Object.assign({}, opts.headers || {});
    if (state.token) headers["Authorization"] = "Bearer " + state.token;
    if (opts.body && !headers["Content-Type"]) headers["Content-Type"] = "application/json";
    const resp = await fetch(path, Object.assign({}, opts, { headers }));
    const text = await resp.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
    if (!resp.ok) {
      const detail = data.detail || resp.statusText || ("HTTP " + resp.status);
      throw new Error(detail);
    }
    return data;
  }

  function loadPreset(name) {
    const p = PRESETS[name];
    if (!p) return;
    $("fSrcTitle").value = p.title;
    $("fSrcStance").value = p.stance;
    $("fSrcContent").value = p.content;
    $("fSrcDataset").value = JSON.stringify(p.dataset, null, 2);
    $("fDomain").value = p.domain;
    $("fQuestion").value = p.question;
    if ($("fTool").querySelector('option[value="' + p.tool + '"]')) {
      $("fTool").value = p.tool;
      updateToolHint();
    }
  }

  function populateTools(toolsList, schemas) {
    state.tools = schemas || {};
    const sel = $("fTool");
    const prev = sel.value || "two_sample_ttest";
    const list = (toolsList && toolsList.length)
      ? toolsList
      : ["two_sample_ttest", "descriptive_stats", "ols_regression",
         "rolling_sharpe_backtest", "correlation_matrix"];
    sel.innerHTML = list.map(
      (t) => '<option value="' + esc(t) + '">' + esc(t) + "</option>"
    ).join("");
    if (list.includes(prev)) sel.value = prev;
    updateToolHint();
  }

  function updateToolHint() {
    const t = $("fTool").value;
    const s = state.tools[t];
    if (!s) { $("toolHint").textContent = ""; return; }
    const req = (s.required_fields || []).join(", ");
    $("toolHint").textContent = (s.description || "") + (req ? " | Required: " + req : "");
  }

  async function refreshHealth() {
    try {
      const h = await apiFetch("/health");
      const ok = h.status === "ok";
      $("healthDot").className = "dot " + (ok ? "ok" : "warn");
      $("healthText").textContent = "Health: " + h.status + " (" + h.audit_entries + " audit)";
    } catch (e) {
      $("healthDot").className = "dot bad";
      $("healthText").textContent = "Health: unreachable";
    }
  }

  async function refreshMetrics() {
    if (!state.token) return;
    try {
      const m = await apiFetch("/metrics");
      $("mTotalJobs").textContent = m.total_jobs ?? "-";
      $("mCompleted").textContent = m.completed ?? "-";
      $("mReview").textContent = m.awaiting_review ?? "-";
      $("mFailed").textContent = m.failed ?? "-";
      $("mTools").textContent = m.total_tool_executions ?? "-";
      $("mAvgMs").textContent =
        m.avg_duration_ms != null ? Number(m.avg_duration_ms).toFixed(1) : "-";
      $("mAudit").textContent = m.audit_entries ?? "-";
    } catch (_) {}
  }

  async function verifyAudit() {
    if (!state.token) {
      showBanner("Connect a reviewer or admin token to verify the HMAC audit chain.", "err");
      return;
    }
    try {
      const r = await apiFetch("/audit/verify");
      $("auditDot").className = "dot " + (r.verified ? "ok" : "bad");
      $("auditText").textContent = "HMAC Audit: " + (r.verified ? "VERIFIED" : "TAMPERED")
        + " (" + r.entries + ")";
      showBanner("HMAC audit chain check: " + (r.verified ? "PASS" : "FAIL")
        + " across " + r.entries + " entries.", r.verified ? "ok" : "err");
    } catch (e) {
      $("auditDot").className = "dot warn";
      $("auditText").textContent = "HMAC Audit: " + e.message;
      showBanner("Audit verify: " + e.message, "err");
    }
  }

  async function loadTools() {
    if (!state.token) { populateTools(null, null); return; }
    try {
      const r = await apiFetch("/tools");
      populateTools(r.tools, r.schemas);
    } catch (_) {
      populateTools(null, null);
    }
  }

  async function refreshJobs() {
    if (!state.token) {
      $("jobList").innerHTML = '<div style="color:var(--muted);font-size:12px;">' +
        "Connect a Bearer token to list research jobs.</div>";
      return;
    }
    try {
      const r = await apiFetch("/jobs?limit=50");
      const jobs = r.jobs || [];
      if (!jobs.length) {
        $("jobList").innerHTML = '<div style="color:var(--muted);font-size:12px;">' +
          "No research jobs found yet. Submit one above.</div>";
        return;
      }
      $("jobList").innerHTML = jobs.map((j) => {
        const active = j.job_id === state.selectedJobId ? " active" : "";
        return '<div class="job-item' + active + '" data-job="' + esc(j.job_id) + '">' +
          '<div class="job-item-top">' +
            '<span class="mono" style="font-size:11px;color:var(--accent);">' +
              esc(j.job_id) + "</span>" +
            '<span class="badge ' + esc(j.status) + '">' + esc(j.status) + "</span>" +
          "</div>" +
          '<div class="job-q">' + esc(j.question) + "</div>" +
          '<div class="job-meta">' +
            "<span>" + esc(j.domain) + "</span>" +
            "<span>profile:" + esc(j.workflow_profile || "standard") + "</span>" +
          "</div>" +
        "</div>";
      }).join("");
      $("jobList").querySelectorAll(".job-item").forEach((el) => {
        el.addEventListener("click", () => selectJob(el.getAttribute("data-job")));
      });
    } catch (e) {
      showBanner("Failed to load jobs: " + e.message, "err");
    }
  }

  function buildDagWaves(steps, checkpoints, telemetrySteps) {
    if (!steps || !steps.length) return '<div style="color:var(--muted);">No plan steps.</div>';
    const doneSet = new Set((checkpoints || []).filter((c) => c.status === "done")
      .map((c) => c.step_id));
    const telMap = {};
    (telemetrySteps || []).forEach((t) => { telMap[t.step_id] = t; });
    const waves = [];
    const placed = new Set();
    let remaining = steps.slice();
    let guard = 0;
    while (remaining.length && guard < 30) {
      guard++;
      const wave = remaining.filter((s) =>
        (s.depends_on || []).every((d) => placed.has(d)));
      const batch = wave.length ? wave : [remaining[0]];
      waves.push(batch);
      batch.forEach((s) => placed.add(s.step_id));
      remaining = remaining.filter((s) => !placed.has(s.step_id));
    }
    return waves.map((wave, idx) => {
      const nodes = wave.map((s) => {
        const isDone = doneSet.has(s.step_id);
        const tel = telMap[s.step_id];
        const cls = isDone ? "done" : (tel && tel.status === "failed" ? "failed" : "pending");
        const statTxt = isDone ? "done" : (tel ? tel.status : "pending");
        const telLine = tel
          ? (Number(tel.duration_ms || 0).toFixed(1) + "ms" +
             (tel.tokens_in || tel.tokens_out
               ? " &middot; tok " + (tel.tokens_in || 0) + "/" + (tel.tokens_out || 0) : "") +
             (tel.retries ? " &middot; retries " + tel.retries : ""))
          : "not run";
        return '<div class="dag-node ' + cls + '">' +
          '<div style="display:flex;justify-content:space-between;gap:6px;align-items:center;">' +
            '<span class="dag-node-id">' + esc(s.step_id) + "</span>" +
            '<span class="badge ' + esc(statTxt) + '">' + esc(statTxt) + "</span>" +
          "</div>" +
          '<div class="dag-node-sub">' + esc(s.kind) +
            (s.tool_name ? " &middot; <code>" + esc(s.tool_name) + "</code>" : "") +
            (s.branch_id ? " &middot; " + esc(s.branch_id) : "") +
          "</div>" +
          '<div class="dag-node-sub mono">' + telLine + "</div>" +
        "</div>";
      }).join("");
      return '<div class="dag-wave"><div class="dag-wave-title">Wave ' + (idx + 1) +
        "</div>" + nodes + "</div>";
    }).join("");
  }

  function renderCiBar(h) {
    const eff = h.effect_size;
    const lo = h.ci_low;
    const hi = h.ci_high;
    if (eff == null || lo == null || hi == null) {
      return '<div style="font-size:11px;color:var(--muted);">Awaiting numeric estimate.</div>';
    }
    const minV = Math.min(0, lo, eff, hi);
    const maxV = Math.max(0, lo, eff, hi);
    const span = (maxV - minV) || 1;
    const pad = span * 0.12;
    const a = minV - pad;
    const b = maxV + pad;
    const pct = (x) => Math.max(0, Math.min(100, ((x - a) / (b - a)) * 100));
    const pZero = pct(0);
    const pLo = pct(lo);
    const pHi = pct(hi);
    const pEff = pct(eff);
    return '<div class="ci-wrap">' +
      '<div style="display:flex;justify-content:space-between;font-size:11px;" class="mono">' +
        "<span>effect=" + Number(eff).toFixed(4) + "</span>" +
        "<span>95% CI [" + Number(lo).toFixed(4) + ", " + Number(hi).toFixed(4) + "]</span>" +
        "<span>p=" + (h.p_value != null ? Number(h.p_value).toFixed(4) : "-") + "</span>" +
      "</div>" +
      '<div class="ci-track">' +
        '<div class="ci-zero" style="left:' + pZero.toFixed(1) + '%;"></div>' +
        '<div class="ci-bar" style="left:' + pLo.toFixed(1) + "%;width:" +
          Math.max(1.5, pHi - pLo).toFixed(1) + '%;"></div>' +
        '<div class="ci-point" style="left:' + pEff.toFixed(1) + '%;"></div>' +
      "</div>" +
    "</div>";
  }

  function renderJobDetails(job, tel) {
    $("inspEmpty").classList.add("hidden");
    $("inspBody").classList.remove("hidden");
    $("inspJobId").textContent = job.job_id;

    const rep = job.report || null;
    const status = (rep && rep.status) || job.status || "unknown";
    $("inspStatus").textContent = status;
    $("inspStatus").className = "badge " + status;
    $("inspDomain").textContent = job.domain || "-";
    $("inspProfile").textContent = "profile: " + (job.workflow_profile || "standard");
    $("inspReviewBadge").textContent = "review: " + (job.review_approved ? "approved" : "pending");
    $("inspReviewBadge").className = "badge " + (job.review_approved ? "ok" : "warn");
    $("inspQuestion").textContent = (rep && rep.question) || job.question || "";

    ["btnRunJob", "btnApproveJob", "btnCancelJob", "btnStreamEvents",
     "btnExportBundle", "btnExportTrading"].forEach((id) => { $(id).disabled = false; });

    const steps = (job.plan && job.plan.steps) || [];
    const checkpoints = job.checkpoints || (rep && rep.completed_steps
      ? rep.completed_steps.map((s) => ({ step_id: s, status: "done" })) : []);
    $("dagWaves").innerHTML = buildDagWaves(steps, checkpoints, (tel && tel.steps) || []);

    const hyps = (rep && rep.hypotheses) || job.hypotheses || [];
    $("hypGrid").innerHTML = hyps.length ? hyps.map((h) => {
      const v = h.verdict || "pending";
      return '<div class="hyp-card">' +
        '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">' +
          '<span class="mono" style="font-weight:700;">' + esc(h.hypothesis_id) + "</span>" +
          '<span class="badge ' + esc(v) + '">' + esc(v) + "</span>" +
        "</div>" +
        '<div style="margin-top:6px;font-size:13px;">' + esc(h.statement) + "</div>" +
        '<div style="margin-top:4px;font-size:11px;color:var(--muted);">Null: ' +
          esc(h.null_hypothesis) + "</div>" +
        renderCiBar(h) +
        '<div style="font-size:12px;color:var(--muted);">' +
          esc(h.uncertainty_note || "Awaiting execution.") + "</div>" +
      "</div>";
    }).join("") : '<div style="color:var(--muted);">No hypotheses registered yet.</div>';

    const neg = (rep && rep.negative_results_summary) || "";
    const unc = (rep && rep.uncertainty_summary) || "";
    $("negSummary").textContent = neg || "No negative results or contradictions recorded yet.";
    $("uncSummary").textContent = unc ? ("Uncertainty: " + unc) : "";

    const cites = (rep && rep.citations) || job.sources || [];
    $("citeTbody").innerHTML = cites.length ? cites.map((c) => {
      const inj = Number(c.injection_blocked || 0) === 1;
      return "<tr>" +
        '<td class="mono">' + esc(c.source_id) + "</td>" +
        "<td>" + esc(c.title) + "</td>" +
        '<td class="mono">' + esc(c.origin) + "</td>" +
        '<td><span class="badge ' + esc(c.stance) + '">' + esc(c.stance) + "</span></td>" +
        '<td class="mono" title="' + esc(c.sha256) + '">' +
          esc(String(c.sha256 || "").slice(0, 14)) + "...</td>" +
        "<td>" + (inj ? '<span class="badge bad">injection quarantined</span>'
          : '<span class="badge ok">clean</span>') + "</td>" +
      "</tr>";
    }).join("") : '<tr><td colspan="6" style="color:var(--muted);">No sources.</td></tr>';

    const ver = rep && rep.verification;
    if (!ver) {
      $("verBadge").textContent = "not yet verified";
      $("verBadge").className = "badge";
      $("verSummary").textContent =
        "Run the job through independent verification to populate scorecard.";
      $("scoreGrid").innerHTML = "";
      $("violationsBox").innerHTML = "";
    } else {
      $("verBadge").textContent = ver.passed ? "PASSED" : "FAILED";
      $("verBadge").className = "badge " + (ver.passed ? "passed" : "failed");
      $("verSummary").innerHTML =
        "Rubric Score: <strong>" + Number(ver.rubric_score).toFixed(2) + "</strong>" +
        " &middot; Citations Checked: " + (ver.checked_citations ?? 0) +
        (ver.recomputed_checks != null
          ? " &middot; Recomputed Checks: " + ver.recomputed_checks : "");
      const dims = [
        ["Citation Integrity", ver.citation_integrity],
        ["Reproducibility", ver.reproducibility_ok],
        ["Transparency", ver.transparency_ok],
      ];
      if (ver.statistical_rigor_ok !== undefined) {
        dims.push(["Statistical Rigor", ver.statistical_rigor_ok]);
      }
      if (ver.provenance_graph_ok !== undefined) {
        dims.push(["Provenance Graph", ver.provenance_graph_ok]);
      }
      const sc = ver.scorecard || {};
      Object.keys(sc).forEach((k) => {
        dims.push(["score:" + k, Number(sc[k])]);
      });
      $("scoreGrid").innerHTML = dims.map(([name, val]) => {
        const isBool = typeof val === "boolean";
        const pct = isBool ? (val ? 100 : 0) : Math.max(0, Math.min(100, Number(val) * 100));
        const txt = isBool ? (val ? "PASS" : "FAIL") : Number(val).toFixed(2);
        const col = (isBool ? val : val >= 0.8) ? "var(--ok)" : "var(--bad)";
        return '<div class="score-item">' +
          '<div style="display:flex;justify-content:space-between;font-size:11px;">' +
            "<span>" + esc(name) + "</span>" +
            '<span class="mono" style="color:' + col + ';">' + esc(txt) + "</span>" +
          "</div>" +
          '<div class="bar-bg"><div class="bar-fill" style="width:' + pct + "%;background:" +
            col + ';"></div></div>' +
        "</div>";
      }).join("");
      const viols = ver.violations || [];
      $("violationsBox").innerHTML = viols.length
        ? viols.map((v) => '<span class="badge bad" style="margin-right:6px;">' +
            esc(v) + "</span>").join("")
        : '<span class="badge ok">0 violations</span>';
    }
  }

  async function selectJob(jobId) {
    state.selectedJobId = jobId;
    document.querySelectorAll(".job-item").forEach((el) => {
      el.classList.toggle("active", el.getAttribute("data-job") === jobId);
    });
    try {
      const [job, tel] = await Promise.all([
        apiFetch("/jobs/" + encodeURIComponent(jobId)),
        apiFetch("/jobs/" + encodeURIComponent(jobId) + "/telemetry").catch(() => null),
      ]);
      renderJobDetails(job, tel);
    } catch (e) {
      showBanner("Failed to inspect job " + jobId + ": " + e.message, "err");
    }
  }

  async function streamJobEvents(jobId) {
    if (!jobId || !state.token) return;
    $("sseLog").textContent = "";
    $("sseState").textContent = "streaming...";
    try {
      const resp = await fetch("/jobs/" + encodeURIComponent(jobId) + "/events?once=true", {
        headers: { "Authorization": "Bearer " + state.token },
      });
      if (!resp.ok || !resp.body) {
        throw new Error("HTTP " + resp.status);
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split("\\n\\n");
        buf = parts.pop() || "";
        for (const frame of parts) {
          if (frame.trim()) $("sseLog").textContent += frame + "\\n\\n";
        }
      }
      if (buf.trim()) $("sseLog").textContent += buf + "\\n";
      $("sseState").textContent = "closed cleanly";
    } catch (e) {
      $("sseState").textContent = "error: " + e.message;
    }
  }

  async function submitJob(autoRun) {
    if (!state.token) {
      showBanner("Connect a researcher or admin token before submitting a job.", "err");
      return;
    }
    const payload = {
      question: $("fQuestion").value.trim(),
      domain: $("fDomain").value,
      workflow_profile: $("fProfile").value,
      primary_tool: $("fTool").value,
      budget: {
        max_steps: Number($("bSteps").value),
        max_tool_calls: Number($("bTools").value),
        max_wall_seconds: Number($("bWall").value),
        max_sources: Number($("bSources").value),
        max_tokens: Number($("bTokens").value),
        max_cost_usd: Number($("bCost").value),
        max_retries: Number($("bRetries").value),
        require_review: $("fRequireReview").checked,
      },
      source_paths: [],
      inline_sources: [],
    };
    if (state.sourceMode === "paths") {
      payload.source_paths = $("fWorkspacePaths").value
        .split(/[\\n,]+/).map((s) => s.trim()).filter(Boolean);
    } else {
      let ds = {};
      const dsRaw = $("fSrcDataset").value.trim();
      if (dsRaw) {
        try { ds = JSON.parse(dsRaw); }
        catch (err) { showBanner("Invalid Dataset JSON: " + err.message, "err"); return; }
      }
      payload.inline_sources = [{
        title: $("fSrcTitle").value.trim() || "inline_source.json",
        stance: $("fSrcStance").value,
        content: $("fSrcContent").value,
        dataset: ds,
      }];
    }
    try {
      const created = await apiFetch("/jobs", { method: "POST", body: JSON.stringify(payload) });
      showBanner("Submitted job " + created.job_id + " (" + created.status + ")", "ok");
      await refreshJobs();
      await refreshMetrics();
      await selectJob(created.job_id);
      if (autoRun) {
        await runSelectedJob();
      }
    } catch (e) {
      showBanner("Submit failed: " + e.message, "err");
    }
  }

  async function runSelectedJob() {
    if (!state.selectedJobId) return;
    try {
      const res = await apiFetch("/jobs/" + encodeURIComponent(state.selectedJobId) + "/run", {
        method: "POST", body: "{}",
      });
      showBanner("Run result for " + state.selectedJobId + ": " + res.status, "ok");
      await Promise.all([refreshJobs(), refreshMetrics(), refreshHealth()]);
      await selectJob(state.selectedJobId);
      await streamJobEvents(state.selectedJobId);
    } catch (e) {
      showBanner("Run failed: " + e.message, "err");
    }
  }

  async function approveSelectedJob() {
    if (!state.selectedJobId) return;
    try {
      await apiFetch("/jobs/" + encodeURIComponent(state.selectedJobId) + "/approve", {
        method: "POST",
      });
      showBanner("Checkpoint approved for " + state.selectedJobId, "ok");
      await selectJob(state.selectedJobId);
      await refreshJobs();
    } catch (e) {
      showBanner("Approve failed: " + e.message, "err");
    }
  }

  async function cancelSelectedJob() {
    if (!state.selectedJobId) return;
    try {
      await apiFetch("/jobs/" + encodeURIComponent(state.selectedJobId) + "/cancel", {
        method: "POST",
      });
      showBanner("Cancelled job " + state.selectedJobId, "ok");
      await Promise.all([refreshJobs(), refreshMetrics()]);
      await selectJob(state.selectedJobId);
    } catch (e) {
      showBanner("Cancel failed: " + e.message, "err");
    }
  }

  function openExportModal(title, data, filename) {
    state.lastExportData = JSON.stringify(data, null, 2);
    state.lastExportName = filename;
    $("exportModalTitle").textContent = title;
    $("exportJsonPre").textContent = state.lastExportData;
    $("exportModal").classList.remove("hidden");
  }

  async function exportSelected(kind) {
    if (!state.selectedJobId) return;
    const path = kind === "bundle"
      ? "/jobs/" + encodeURIComponent(state.selectedJobId) + "/export-bundle"
      : "/jobs/" + encodeURIComponent(state.selectedJobId) + "/export-trading";
    try {
      const data = await apiFetch(path);
      openExportModal(
        (kind === "bundle" ? "Research Bundle: " : "Trading Hypotheses: ") + state.selectedJobId,
        data,
        state.selectedJobId + "_" + kind + ".json"
      );
    } catch (e) {
      showBanner("Export failed: " + e.message, "err");
    }
  }

  async function rotateRoleToken() {
    const role = $("rotateRole").value;
    try {
      const res = await apiFetch("/auth/rotate", {
        method: "POST",
        body: JSON.stringify({ role }),
      });
      openExportModal(
        "Rotated Bearer Token (" + role + ")", res, "rotated_" + role + "_token.json"
      );
      showBanner("Rotated token for role '" + role + "'. Save it from the modal.", "ok");
    } catch (e) {
      showBanner("Rotate failed: " + e.message, "err");
    }
  }

  async function refreshAll() {
    await refreshHealth();
    await loadTools();
    await refreshMetrics();
    await refreshJobs();
    if (state.selectedJobId && state.token) {
      await selectJob(state.selectedJobId);
    }
  }

  $("btnConnect").addEventListener("click", () => {
    state.token = $("tokenInput").value.trim();
    if (state.token) sessionStorage.setItem(TOKEN_KEY, state.token);
    else sessionStorage.removeItem(TOKEN_KEY);
    updateAuthUI();
    showBanner(state.token ? "Bearer token saved to sessionStorage." : "Token cleared.", "ok");
    refreshAll();
  });
  $("btnLogout").addEventListener("click", () => {
    state.token = "";
    sessionStorage.removeItem(TOKEN_KEY);
    updateAuthUI();
    showBanner("Logged out.", "ok");
    refreshAll();
  });
  $("btnToggleToken").addEventListener("click", () => {
    const inp = $("tokenInput");
    const show = inp.type === "password";
    inp.type = show ? "text" : "password";
    $("btnToggleToken").textContent = show ? "Hide" : "Show";
  });
  $("btnVerifyAudit").addEventListener("click", verifyAudit);
  $("btnRefreshAll").addEventListener("click", refreshAll);
  $("btnRefreshJobs").addEventListener("click", refreshJobs);
  $("btnRotateToken").addEventListener("click", rotateRoleToken);
  $("fTool").addEventListener("change", updateToolHint);
  $("tabInline").addEventListener("click", () => {
    state.sourceMode = "inline";
    $("tabInline").classList.add("active");
    $("tabPaths").classList.remove("active");
    $("paneInline").classList.remove("hidden");
    $("panePaths").classList.add("hidden");
  });
  $("tabPaths").addEventListener("click", () => {
    state.sourceMode = "paths";
    $("tabPaths").classList.add("active");
    $("tabInline").classList.remove("active");
    $("panePaths").classList.remove("hidden");
    $("paneInline").classList.add("hidden");
  });
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => loadPreset(btn.getAttribute("data-preset")));
  });
  $("btnSubmit").addEventListener("click", () => submitJob(false));
  $("btnSubmitRun").addEventListener("click", () => submitJob(true));
  $("btnRunJob").addEventListener("click", runSelectedJob);
  $("btnApproveJob").addEventListener("click", approveSelectedJob);
  $("btnCancelJob").addEventListener("click", cancelSelectedJob);
  $("btnStreamEvents").addEventListener("click", () => streamJobEvents(state.selectedJobId));
  $("btnExportBundle").addEventListener("click", () => exportSelected("bundle"));
  $("btnExportTrading").addEventListener("click", () => exportSelected("trading"));
  $("btnCloseExport").addEventListener("click", () => $("exportModal").classList.add("hidden"));
  $("btnCopyExport").addEventListener("click", async () => {
    if (navigator.clipboard && state.lastExportData) {
      await navigator.clipboard.writeText(state.lastExportData);
      showBanner("Copied JSON to clipboard.", "ok");
    }
  });
  $("btnDownloadExport").addEventListener("click", () => {
    if (!state.lastExportData) return;
    const blob = new Blob([state.lastExportData], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = state.lastExportName;
    a.click();
    URL.revokeObjectURL(url);
  });

  updateAuthUI();
  loadPreset("quant");
  refreshAll();
})();
</script>
</body>
</html>
"""


def render_dashboard_html() -> str:
    """Return the self-contained offline Research Workbench HTML page."""
    return _HTML_TEMPLATE
