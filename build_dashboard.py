"""
build_dashboard.py
Reads output/metrics.json + 8 PNG charts, encodes as base64,
and writes a fully self-contained index.html dashboard.
"""

import base64, json, os

# ── helpers ───────────────────────────────────────────────────────────────────
def b64_img(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()

def pct(v):
    return f"{v * 100:.1f}%"

def fmt_cell(k, v):
    """Format a metric value for table cells — fixes the f-string bug."""
    if k == "auc_roc":
        return f"{v:.3f}"
    return pct(v)

# ── load data ─────────────────────────────────────────────────────────────────
with open("output/metrics.json") as f:
    data = json.load(f)

metrics     = data["metrics"]
ds_info     = data["dataset_info"]
model_names = list(metrics.keys())
best_model  = max(model_names, key=lambda n: metrics[n]["auc_roc"])

# ── load charts (8 total) ─────────────────────────────────────────────────────
charts = {
    "comparison":   b64_img("output/charts/model_comparison.png"),
    "roc":          b64_img("output/charts/roc_curves.png"),
    "confusion":    b64_img("output/charts/confusion_matrices.png"),
    "importance":   b64_img("output/charts/feature_importance.png"),
    "pr":           b64_img("output/charts/precision_recall.png"),
    "score_dist":   b64_img("output/charts/score_distribution.png"),
    "correlation":  b64_img("output/charts/correlation_heatmap.png"),
    "distribution": b64_img("output/charts/data_distribution.png"),
}

# ── model styles ──────────────────────────────────────────────────────────────
MODEL_COLORS = {
    "Logistic Regression": "#06b6d4",
    "Decision Tree":       "#f59e0b",
    "Random Forest":       "#7c3aed",
}
MODEL_ICONS = {
    "Logistic Regression": "📈",
    "Decision Tree":       "🌳",
    "Random Forest":       "🌲",
}

# ── metric cards ──────────────────────────────────────────────────────────────
cards_html = ""
for name in model_names:
    m     = metrics[name]
    color = MODEL_COLORS[name]
    icon  = MODEL_ICONS[name]
    badge = " ⭐ Best Model" if name == best_model else ""
    cards_html += f"""
        <div class="model-card" style="--accent:{color}">
          <div class="model-card-header">
            <span class="model-icon">{icon}</span>
            <h3>{name}<span class="badge">{badge}</span></h3>
          </div>
          <div class="metric-grid">
            <div class="metric-item">
              <span class="metric-label">Accuracy</span>
              <span class="metric-value">{pct(m['accuracy'])}</span>
            </div>
            <div class="metric-item">
              <span class="metric-label">Precision</span>
              <span class="metric-value">{pct(m['precision'])}</span>
            </div>
            <div class="metric-item">
              <span class="metric-label">Recall</span>
              <span class="metric-value">{pct(m['recall'])}</span>
            </div>
            <div class="metric-item">
              <span class="metric-label">F1-Score</span>
              <span class="metric-value">{pct(m['f1_score'])}</span>
            </div>
            <div class="metric-item wide">
              <span class="metric-label">AUC-ROC</span>
              <span class="metric-value highlight">{m['auc_roc']:.3f}</span>
              <div class="auc-bar">
                <div class="auc-fill" style="width:{m['auc_roc']*100:.1f}%; background:var(--accent)"></div>
              </div>
            </div>
          </div>
        </div>"""

# ── comparison table ──────────────────────────────────────────────────────────
metric_keys   = ["accuracy", "precision", "recall", "f1_score", "auc_roc"]
metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]

table_rows = ""
for name in model_names:
    m         = metrics[name]
    color     = MODEL_COLORS[name]
    icon      = MODEL_ICONS[name]
    best_mark = "★" if name == best_model else ""
    cells = "".join(
        f"<td>{fmt_cell(k, m[k])}</td>"
        for k in metric_keys
    )
    row_class = "best-row" if name == best_model else ""
    table_rows += f"""
        <tr class="{row_class}">
          <td><span style="color:{color}">{icon} {name}</span> <span class="best-mark">{best_mark}</span></td>
          {cells}
        </tr>"""

# ── chart tabs config ─────────────────────────────────────────────────────────
TABS = [
    ("tab-comparison",   "Model Comparison",      "comparison",
     "Side-by-side comparison of Accuracy, Precision, Recall, F1-Score, and AUC-ROC across all classifiers."),
    ("tab-roc",          "ROC Curves",             "roc",
     "ROC curves plot True Positive Rate vs False Positive Rate. A curve closer to the top-left corner (AUC → 1.0) indicates better discrimination."),
    ("tab-cm",           "Confusion Matrices",     "confusion",
     "Confusion matrices show the count of True Positives, True Negatives, False Positives, and False Negatives for each model."),
    ("tab-fi",           "Feature Importance",     "importance",
     "Random Forest feature importances reveal which input variables contribute most to predicting loan defaults."),
    ("tab-pr",           "Precision-Recall",       "pr",
     "Precision-Recall curves are especially useful for imbalanced datasets. Average Precision (AP) summarizes the area under the PR curve."),
    ("tab-score",        "Score Distributions",    "score_dist",
     "Histograms of predicted default probabilities split by true class. Well-separated peaks indicate a confident, high-quality model."),
    ("tab-corr",         "Correlation Heatmap",    "correlation",
     "Pearson correlation matrix of all features and the target variable. Reveals multicollinearity and feature-target relationships."),
    ("tab-dist",         "Data Distributions",     "distribution",
     "Class balance donut, top-feature boxplots by class, and histograms of key features — showing how defaulters differ from non-defaulters."),
]

tab_buttons = ""
tab_panels  = ""
for i, (tid, label, chart_key, desc) in enumerate(TABS):
    active_btn   = " active" if i == 0 else ""
    active_panel = " active" if i == 0 else ""
    tab_buttons += f'<button class="tab-btn{active_btn}" onclick="switchTab(this,\'{tid}\')" id="btn-{tid}">{label}</button>\n    '
    tab_panels  += f"""
  <div id="{tid}" class="tab-panel{active_panel}">
    <div class="chart-card">
      <img src="{charts[chart_key]}" alt="{label}"/>
      <p class="chart-desc">{desc}</p>
    </div>
  </div>
"""

# ── full HTML ─────────────────────────────────────────────────────────────────
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>ML Predictive Modeling Dashboard — Loan Default Prediction</title>
<meta name="description" content="Interactive machine learning dashboard comparing Logistic Regression, Decision Tree, and Random Forest models for loan default prediction, with 8 chart types."/>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@400;600;700;800&display=swap" rel="stylesheet"/>
<style>
*, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
:root {{
  --bg:        #070a12;
  --surface:   #0e1121;
  --card:      #141728;
  --card2:     #1a1d30;
  --border:    #252840;
  --text:      #e2e8f0;
  --muted:     #8892a4;
  --violet:    #7c3aed;
  --cyan:      #06b6d4;
  --amber:     #f59e0b;
  --green:     #10b981;
  --font-body: "Inter", sans-serif;
  --font-head: "Outfit", sans-serif;
  --r:         14px;
  --r-sm:      8px;
}}

html {{ scroll-behavior: smooth; }}
body {{
  background: var(--bg);
  color: var(--text);
  font-family: var(--font-body);
  font-size: 15px;
  line-height: 1.6;
  min-height: 100vh;
}}

/* ── ambient orbs ── */
body::before, body::after {{
  content: ""; position: fixed; border-radius: 50%;
  filter: blur(130px); z-index: 0; pointer-events: none;
}}
body::before {{
  width: 560px; height: 560px;
  background: radial-gradient(circle, rgba(124,58,237,.16) 0%, transparent 70%);
  top: -140px; left: -110px;
}}
body::after {{
  width: 440px; height: 440px;
  background: radial-gradient(circle, rgba(6,182,212,.10) 0%, transparent 70%);
  bottom: -90px; right: -70px;
}}

.wrapper {{ position: relative; z-index: 1; max-width: 1360px; margin: 0 auto; padding: 0 28px 72px; }}

/* ── header ── */
header {{
  padding: 52px 0 44px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 52px;
}}
.header-top {{ display: flex; align-items: center; gap: 16px; margin-bottom: 18px; }}
.header-badge {{
  display: inline-flex; align-items: center; gap: 6px;
  background: rgba(124,58,237,.15); border: 1px solid rgba(124,58,237,.4);
  color: #a78bfa; font-size: 12px; font-weight: 600;
  padding: 5px 14px; border-radius: 999px; letter-spacing: .05em;
}}
.chart-count-badge {{
  background: rgba(6,182,212,.12); border: 1px solid rgba(6,182,212,.35);
  color: #67e8f9; font-size: 11px; font-weight: 600;
  padding: 4px 12px; border-radius: 999px; letter-spacing: .04em;
}}
header h1 {{
  font-family: var(--font-head);
  font-size: clamp(1.9rem, 4vw, 3rem);
  font-weight: 800;
  background: linear-gradient(135deg, #e2e8f0 25%, #7c3aed 65%, #06b6d4 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  background-clip: text; line-height: 1.15;
}}
header p {{ color: var(--muted); font-size: 1rem; max-width: 680px; margin-top: 12px; }}

/* ── stat pills ── */
.stats-row {{ display: flex; flex-wrap: wrap; gap: 12px; margin-top: 28px; }}
.stat-pill {{
  display: flex; align-items: center; gap: 8px;
  background: var(--card); border: 1px solid var(--border);
  padding: 8px 18px; border-radius: 999px; font-size: 13px;
  transition: border-color .2s;
}}
.stat-pill:hover {{ border-color: var(--violet); }}
.stat-pill .val {{ font-weight: 700; color: var(--cyan); }}

/* ── section titles ── */
.section-title {{
  font-family: var(--font-head);
  font-size: 1.35rem; font-weight: 700;
  margin-bottom: 24px;
  display: flex; align-items: center; gap: 10px;
}}
.section-title::after {{
  content: ""; flex: 1; height: 1px;
  background: linear-gradient(90deg, var(--border), transparent);
}}

/* ── model cards ── */
.model-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 20px; margin-bottom: 60px; }}
.model-card {{
  background: var(--card);
  border: 1px solid var(--border);
  border-top: 3px solid var(--accent, var(--violet));
  border-radius: var(--r); padding: 26px;
  transition: transform .25s, box-shadow .25s;
}}
.model-card:hover {{ transform: translateY(-5px); box-shadow: 0 12px 48px rgba(0,0,0,.55); }}
.model-card-header {{ display: flex; align-items: center; gap: 12px; margin-bottom: 22px; }}
.model-icon {{ font-size: 1.9rem; }}
.model-card-header h3 {{
  font-family: var(--font-head); font-size: 1.05rem; font-weight: 700;
  color: var(--accent, var(--violet));
}}
.badge {{
  display: inline-block; font-size: 11px; font-weight: 600;
  background: rgba(124,58,237,.2); color: #c4b5fd;
  border: 1px solid rgba(124,58,237,.35);
  padding: 2px 9px; border-radius: 999px; margin-left: 9px;
}}
.metric-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
.metric-item {{ display: flex; flex-direction: column; gap: 4px; }}
.metric-item.wide {{ grid-column: 1 / -1; }}
.metric-label {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; }}
.metric-value {{ font-size: 1.4rem; font-weight: 700; }}
.metric-value.highlight {{ color: var(--accent, var(--violet)); font-size: 1.65rem; }}
.auc-bar {{
  margin-top: 8px; height: 6px;
  background: rgba(255,255,255,.07); border-radius: 999px; overflow: hidden;
}}
.auc-fill {{
  height: 100%; border-radius: 999px;
  animation: grow 1.3s cubic-bezier(.22,1,.36,1) both;
  animation-delay: .4s;
}}
@keyframes grow {{ from {{ width: 0 !important; }} }}

/* ── chart tabs ── */
.chart-section {{ margin-bottom: 60px; }}
.tab-bar {{
  display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 20px;
}}
.tab-btn {{
  padding: 8px 17px;
  background: var(--card); border: 1px solid var(--border);
  border-radius: var(--r-sm); color: var(--muted);
  font-size: 12.5px; font-weight: 500; cursor: pointer;
  transition: all .2s; white-space: nowrap;
}}
.tab-btn:hover {{ color: var(--text); border-color: #3d4060; }}
.tab-btn.active {{
  background: var(--violet); border-color: var(--violet);
  color: #fff; font-weight: 600;
  box-shadow: 0 0 18px rgba(124,58,237,.45);
}}
.tab-panel {{ display: none; }}
.tab-panel.active {{ display: block; animation: fadeUp .3s ease; }}
@keyframes fadeUp {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: translateY(0); }} }}

.chart-card {{
  background: var(--card); border: 1px solid var(--border);
  border-radius: var(--r); padding: 28px; text-align: center;
}}
.chart-card img {{ max-width: 100%; border-radius: var(--r-sm); }}
.chart-desc {{ color: var(--muted); font-size: 13px; margin-top: 14px; line-height: 1.65; max-width: 820px; margin-left: auto; margin-right: auto; }}

/* ── table ── */
.table-section {{ margin-bottom: 60px; }}
.table-wrapper {{
  background: var(--card); border: 1px solid var(--border);
  border-radius: var(--r); overflow: auto;
}}
table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
thead th {{
  background: var(--card2); color: var(--muted);
  font-size: 11px; text-transform: uppercase; letter-spacing: .07em;
  padding: 14px 20px; text-align: left; border-bottom: 1px solid var(--border);
  cursor: pointer; user-select: none; white-space: nowrap; transition: color .15s;
}}
thead th:hover {{ color: var(--text); }}
thead th.sorted {{ color: var(--violet); }}
tbody tr {{ border-bottom: 1px solid var(--border); transition: background .15s; }}
tbody tr:last-child {{ border-bottom: none; }}
tbody tr:hover {{ background: rgba(255,255,255,.025); }}
tbody tr.best-row {{ background: rgba(124,58,237,.07); }}
tbody td {{ padding: 13px 20px; }}
.best-mark {{ color: #fbbf24; }}

/* ── footer ── */
footer {{
  border-top: 1px solid var(--border);
  padding: 28px 0 0; text-align: center;
  color: var(--muted); font-size: 13px;
}}
footer span {{ color: var(--violet); }}

@media (max-width: 720px) {{
  .model-cards {{ grid-template-columns: 1fr; }}
  thead th, tbody td {{ padding: 10px 12px; }}
  .tab-btn {{ padding: 7px 12px; font-size: 12px; }}
}}
</style>
</head>
<body>
<div class="wrapper">

<!-- HEADER -->
<header>
  <div class="header-top">
    <span class="header-badge">🤖 Machine Learning</span>
    <span class="chart-count-badge">📊 8 Chart Types</span>
  </div>
  <h1>Predictive Modeling Dashboard</h1>
  <p>Supervised learning pipeline for <strong>Loan Default Prediction</strong> — comparing Logistic Regression, Decision Tree, and Random Forest with comprehensive visual analytics.</p>
  <div class="stats-row">
    <div class="stat-pill">📋 Dataset <span class="val">{ds_info['n_samples']:,} samples</span></div>
    <div class="stat-pill">🔢 Features <span class="val">{ds_info['n_features']}</span></div>
    <div class="stat-pill">🧪 Train / Test <span class="val">{ds_info['n_train']:,} / {ds_info['n_test']:,}</span></div>
    <div class="stat-pill">🤖 Models <span class="val">3 algorithms</span></div>
    <div class="stat-pill">🏆 Best Model <span class="val">{best_model}</span></div>
    <div class="stat-pill">🎯 Best AUC <span class="val">{metrics[best_model]['auc_roc']:.3f}</span></div>
  </div>
</header>

<!-- MODEL CARDS -->
<section>
  <div class="section-title">📋 Model Performance Overview</div>
  <div class="model-cards">
    {cards_html}
  </div>
</section>

<!-- CHART TABS -->
<section class="chart-section">
  <div class="section-title">📈 Visualizations <small style="font-size:.75rem;font-weight:400;color:var(--muted);margin-left:6px">8 chart types</small></div>
  <div class="tab-bar">
    {tab_buttons}
  </div>
  {tab_panels}
</section>

<!-- METRICS TABLE -->
<section class="table-section">
  <div class="section-title">📊 Detailed Metrics Comparison</div>
  <div class="table-wrapper">
    <table id="metrics-table">
      <thead>
        <tr>
          <th onclick="sortTable(0)">Model</th>
          <th onclick="sortTable(1)">Accuracy</th>
          <th onclick="sortTable(2)">Precision</th>
          <th onclick="sortTable(3)">Recall</th>
          <th onclick="sortTable(4)">F1-Score</th>
          <th onclick="sortTable(5)" class="sorted">AUC-ROC ▼</th>
        </tr>
      </thead>
      <tbody>
        {table_rows}
      </tbody>
    </table>
  </div>
</section>

<!-- FOOTER -->
<footer>
  <p>Built with <span>scikit-learn · pandas · matplotlib · seaborn</span> &nbsp;|&nbsp; 8 chart types · Supervised Learning Pipeline</p>
</footer>
</div>

<script>
function switchTab(btn, panelId) {{
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById(panelId).classList.add('active');
}}

let sortDir = {{}};
function sortTable(col) {{
  const table = document.getElementById('metrics-table');
  const tbody = table.querySelector('tbody');
  const rows  = Array.from(tbody.querySelectorAll('tr'));
  sortDir[col] = !sortDir[col];

  rows.sort((a, b) => {{
    const va = a.cells[col].textContent.replace(/[%★]/g, '').trim();
    const vb = b.cells[col].textContent.replace(/[%★]/g, '').trim();
    const na = parseFloat(va), nb = parseFloat(vb);
    const cmp = isNaN(na) ? va.localeCompare(vb) : na - nb;
    return sortDir[col] ? -cmp : cmp;
  }});

  rows.forEach(r => tbody.appendChild(r));

  table.querySelectorAll('thead th').forEach((th, i) => {{
    th.classList.toggle('sorted', i === col);
    const base = th.textContent.replace(/ [▲▼]$/, '');
    th.textContent = i === col ? base + (sortDir[col] ? ' ▼' : ' ▲') : base;
  }});
}}
</script>
</body>
</html>"""

# ── write ─────────────────────────────────────────────────────────────────────
with open("index.html", "w", encoding="utf-8") as f:
    f.write(html)

size_kb = os.path.getsize("index.html") / 1024
print(f"\n✔ Dashboard written → index.html  ({size_kb:,.0f} KB)")
print(f"  8 chart tabs embedded as base64.")
print("  Open index.html in your browser to view.")
