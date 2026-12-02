"""Build an offline, interactive reading edition from the research DOCX."""
from base64 import b64encode
from html import escape
from pathlib import Path
import re
from docx import Document
from docx.oxml.ns import qn
import json

ROOT = Path(__file__).resolve().parents[1]
DOCX = ROOT / "outputs" / "Fitness_Activity_Classification_Research_Paper.docx"
FIGURE = ROOT / "work" / "research_pipeline.png"
OUTPUT = ROOT / "outputs" / "Fitness_Activity_Classification_Interactive.html"
METRICS = json.loads((ROOT / "models" / "fitness_metrics.json").read_text(encoding="utf-8"))

def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"

def inline(text):
    text = escape(text)
    text = re.sub(r"\[(\d+(?:,\s*\d+)*)\]", lambda m: "<a class=\"cite\" href=\"#ref-" + m.group(1).split(",")[0] + "\">" + m.group(0) + "</a>", text)
    return text

doc = Document(DOCX)
title = "Participant Held Out Fitness Exercise Classification with KNN and Decision Trees"
subtitle = "A Wearable Sensor Benchmark with a Camera Guided Workout Coach"
author = "Author: [Student Name]  |  Institution: [Institution]"
body = []
headings = []
in_abstract = False
first_title_seen = False
meta_paragraphs = 0
tables_seen = 0
refs_started = False

for item in doc.iter_inner_content():
    if item.__class__.__name__ == "Paragraph":
        text = item.text.strip()
        if not text and not item._p.xpath('.//a:blip'):
            continue
        style = item.style.name if item.style else "Normal"
        if style == "Title" and not first_title_seen:
            first_title_seen = True
            continue
        if first_title_seen and meta_paragraphs < 2 and style == "Normal":
            meta_paragraphs += 1
            continue
        if style.startswith("Heading"):
            level = int(style[-1]) if style[-1:].isdigit() else 2
            ident = slug(text)
            if text == "Abstract":
                in_abstract = True
                headings.append((level, text, ident))
                continue
            if text == "1 Introduction":
                in_abstract = False
            if text == "9 References":
                refs_started = True
            headings.append((level, text, ident))
            body.append(f'<h{min(level,3)} id="{ident}">{escape(text)}</h{min(level,3)}>')
            if text == "5 Results":
                body.append('''<section class="explorer" aria-labelledby="explorer-title">
<div class="explorer-top"><div><span class="eyebrow">INTERACTIVE RESULTS</span><h3 id="explorer-title">Explore exercise recognition</h3><p>Compare the classifiers, choose an evaluation metric, or inspect each exercise class.</p></div><button class="text-button" id="resetExplorer" type="button">Reset view</button></div>
<div class="controls"><label>Classifier<select id="modelChoice"><option value="knn">KNN</option><option value="tree">Decision Tree</option><option value="both">Compare both</option></select></label><label>Measure<select id="metricChoice"><option value="accuracy">Overall accuracy</option><option value="macro_f1">Macro F1</option><option value="macro_precision">Macro precision</option><option value="macro_recall">Macro recall</option><option value="class_f1">Per exercise F1</option></select></label><label id="classFilterLabel">Exercise class<select id="classChoice"><option value="all">All exercise classes</option></select></label></div>
<div id="metricCards" class="metric-cards" aria-live="polite"></div><div id="scoreChart" class="score-chart" role="img" aria-label="Interactive classifier performance comparison"></div><p class="chart-note" id="chartNote"></p></section>''')
            if text == "5.2 Error patterns":
                body.append('''<section class="heatmap-panel"><div class="explorer-top"><div><span class="eyebrow">ERROR PATTERN EXPLORER</span><h3>Inspect the confusion matrix</h3><p>Switch classifiers or highlight an actual exercise. Hover a cell to see its prediction count.</p></div></div><div class="controls"><label>Confusion matrix<select id="matrixModel"><option value="knn">KNN</option><option value="tree">Decision Tree</option></select></label><label>Highlight actual exercise<select id="activityChoice"><option value="all">All exercise classes</option></select></label></div><div id="heatmap" class="heatmap" tabindex="0" aria-label="Interactive exercise classification confusion matrix"></div><div class="legend"><span>Fewer</span><i></i><i></i><i></i><i></i><span>More repetitions</span></div></section>''')
        elif item._p.xpath('.//a:blip'):
            rid = item._p.xpath('.//a:blip')[0].get(qn('r:embed'))
            blob = doc.part.related_parts[rid].blob
            mime = "image/png"
            src = f"data:{mime};base64,{b64encode(blob).decode('ascii')}"
            body.append(f'<figure class="pipeline-figure"><img src="{src}" alt="Diagram of the wearable exercise classification path and the webcam coaching path"><figcaption>Figure 1. Wearable exercise classification and webcam coaching paths in the fitness application.</figcaption></figure>')
        elif text:
            if style.startswith("List Bullet") or style.startswith("List Number"):
                body.append(f'<p class="list-item">{inline(text)}</p>')
            elif re.match(r"^\[\d+\]", text):
                n = re.match(r"^\[(\d+)\]", text).group(1)
                ref = inline(text)
                ref = re.sub(r"\bdoi:\s*(10\.\S+)", lambda m: f'<a href="https://doi.org/{escape(m.group(1).rstrip("."))}" target="_blank" rel="noreferrer">doi: {escape(m.group(1))}</a>', ref)
                body.append(f'<p class="reference" id="ref-{n}">{ref}</p>')
            elif text.startswith("Keywords"):
                body.append(f'<p class="keywords">{inline(text)}</p>')
            elif text.startswith("Figure ") or text.startswith("Table "):
                body.append(f'<p class="caption">{inline(text)}</p>')
            else:
                body.append(f'<p>{inline(text)}</p>')
    else:
        tables_seen += 1
        rows = item.rows
        is_confusion = len(rows) == 7 and len(rows[0].cells) == 7
        if is_confusion:
            body.append('<div class="table-scroll static-confusion"><table><thead><tr>')
            for c in rows[0].cells:
                body.append(f'<th>{escape(c.text)}</th>')
            body.append('</tr></thead><tbody>')
            for row in rows[1:]:
                body.append('<tr>')
                for c in row.cells:
                    body.append(f'<td>{escape(c.text)}</td>')
                body.append('</tr>')
            body.append('</tbody></table></div>')
            continue
        body.append('<div class="table-scroll"><table>')
        for ri, row in enumerate(rows):
            tag = "th" if ri == 0 else "td"
            body.append('<tr>')
            for cell in row.cells:
                body.append(f'<{tag}>{escape(cell.text).replace(chr(10), "<br>")}</{tag}>')
            body.append('</tr>')
        body.append('</table></div>')

abstract_text = next((p.text for p in doc.paragraphs if p.style and p.style.name == "Normal" and p.text.startswith("Fitness applications can identify")), "")
nav = ''.join(f'<a href="#{ident}" data-nav="{ident}"><span>{i:02d}</span>{escape(label)}</a>' for i, (_, label, ident) in enumerate(headings, start=1))

html = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="Interactive research paper comparing KNN and Decision Tree for participant-held-out fitness exercise classification."><title>Fitness Exercise Classification with KNN and Decision Trees</title>
<style>
:root{color-scheme:light;--bg:#f4f6f8;--paper:#fff;--ink:#172234;--muted:#647287;--line:#dce3eb;--blue:#2254d1;--blue2:#477cf0;--cyan:#31b9ad;--pale:#edf3ff;--soft:#f6f8fb;--shadow:0 15px 50px #16233a0e;--nav:#101b30}*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:42px}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.7 Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}.layout{max-width:1440px;margin:auto;display:grid;grid-template-columns:246px minmax(0,1fr);gap:46px;padding:30px 36px 90px}.rail{position:sticky;top:22px;height:calc(100vh - 44px);overflow:auto;padding:18px 12px 20px 0;border-right:1px solid var(--line)}.brand{font-size:11px;font-weight:800;letter-spacing:.18em;color:var(--blue);margin-bottom:24px}.brand b{display:block;color:var(--ink);font-size:18px;letter-spacing:.06em}.progress-label{color:var(--muted);font-size:11px;display:flex;justify-content:space-between}.progress{height:4px;background:#dfe6ef;border-radius:6px;margin:8px 0 21px;overflow:hidden}.progress span{display:block;width:0;height:100%;background:linear-gradient(90deg,var(--blue),var(--cyan));transition:width .2s}.rail nav{display:grid;gap:3px}.rail nav a{font-size:11px;line-height:1.35;color:#607087;display:flex;gap:8px;padding:6px 8px;border-radius:7px}.rail nav a span{font:10px/1.5 ui-monospace,monospace;color:#98a5b8}.rail nav a.active{background:#e9effb;color:#203f8e;font-weight:700}.rail-bottom{position:sticky;bottom:-20px;background:var(--bg);padding:16px 2px 4px;display:flex;gap:7px}.small-btn{border:1px solid var(--line);background:var(--paper);border-radius:8px;padding:7px 9px;font-size:11px;color:var(--ink);cursor:pointer}.small-btn:hover{border-color:#a9bddf}.main{min-width:0;max-width:960px}.hero{padding:45px 46px 37px;border-radius:20px;background:linear-gradient(125deg,#101d34,#18345e 67%,#176765);color:white;position:relative;overflow:hidden;box-shadow:var(--shadow)}.hero:after{content:"";position:absolute;width:430px;height:430px;border:1px solid #ffffff19;border-radius:50%;right:-110px;top:-220px;box-shadow:0 0 0 32px #ffffff08,0 0 0 68px #ffffff05}.eyebrow{display:inline-block;font-size:10px;font-weight:800;letter-spacing:.17em;color:#56d6c6;text-transform:uppercase}.hero h1{font:700 clamp(32px,4vw,49px)/1.12 Georgia,serif;letter-spacing:-.035em;max-width:780px;margin:13px 0}.hero .subtitle{font-size:16px;color:#d1dcf1;max-width:700px;margin:0 0 23px}.byline{font-size:11px;color:#b9c7db;border-top:1px solid #ffffff25;padding-top:17px}.hero-actions{position:relative;z-index:1;display:flex;gap:8px;flex-wrap:wrap;margin-top:18px}.hero-actions button{border:1px solid #ffffff47;background:#ffffff10;color:white;padding:9px 12px;border-radius:9px;cursor:pointer;font-size:12px}.hero-actions button:hover{background:#ffffff22}.hero-actions .download-button{border:1px solid #ffffff47;background:#ffffff10;color:white;padding:9px 12px;border-radius:9px;cursor:pointer;font-size:12px}.hero-actions .download-button:hover{background:#ffffff22;text-decoration:none}.abstract{padding:30px 8px 23px;border-bottom:1px solid var(--line)}.abstract h2{font:700 22px Georgia,serif;margin:0 0 12px}.abstract p{max-width:880px;color:#354258;font:16px/1.75 Georgia,serif;margin:0}.keywords{font:12px/1.6 Inter,sans-serif!important;color:#596b84!important;margin-top:16px!important}.keywords strong{color:var(--ink)}article{padding:4px 8px}article h1{font:700 27px/1.25 Georgia,serif;margin:39px 0 12px;padding-top:10px}article h2{font:700 20px/1.35 Georgia,serif;margin:27px 0 8px}article h3{font:700 17px/1.35 Georgia,serif}article p,article li{font:15px/1.8 Georgia,"Times New Roman",serif;color:#303c4e}article p{margin:0 0 13px}.list-item{position:relative;padding-left:18px}.list-item:before{content:"";position:absolute;left:4px;top:.83em;width:5px;height:5px;border-radius:50%;background:var(--blue2)}article ul,article ol{padding-left:24px;margin:4px 0 15px}article li{padding-left:3px;margin:5px 0}.pipeline-figure{margin:21px 0 28px}.pipeline-figure img{display:block;width:100%;border:1px solid var(--line);border-radius:11px;background:white}.pipeline-figure figcaption,.caption{font:12px/1.5 Inter,sans-serif;color:#6b7788;text-align:center;margin:8px 0 16px}.table-scroll{overflow:auto;margin:10px 0 18px;border:1px solid var(--line);border-radius:10px;background:white}table{width:100%;border-collapse:collapse;font:12px/1.5 Inter,sans-serif;min-width:510px}th,td{border-bottom:1px solid var(--line);padding:9px 10px;text-align:left}th{background:#192e50;color:white;font-weight:700}td{color:#314158}tr:nth-child(even) td{background:#f4f7fb}.reference{font:12px/1.65 Georgia,serif;padding-left:26px;text-indent:-26px;margin-bottom:8px}.reference a{overflow-wrap:anywhere}.explorer,.heatmap-panel{margin:22px 0 27px;padding:23px;border-radius:15px;border:1px solid #dce4f0;background:linear-gradient(150deg,#fff,#f8faff);box-shadow:0 8px 30px #20365b0a}.explorer-top{display:flex;justify-content:space-between;gap:18px;align-items:start}.explorer h3,.heatmap-panel h3{margin:5px 0 4px;font:700 21px Georgia,serif}.explorer-top p{margin:0;color:#728096;font:12px/1.55 Inter,sans-serif}.text-button{border:0;background:none;color:var(--blue);font-weight:700;cursor:pointer;padding:5px}.controls{display:flex;align-items:end;gap:12px;flex-wrap:wrap;margin:18px 0 16px}.controls label,.row-choice{display:grid;gap:5px;color:#5d6b80;font-size:10px;font-weight:800;letter-spacing:.07em;text-transform:uppercase}.controls select,.row-choice select{min-width:156px;padding:9px 28px 9px 10px;border:1px solid var(--line);border-radius:8px;background:white;color:#1e2b3d;font:12px Inter,sans-serif}.segmented{display:flex;gap:4px;margin-left:auto;background:#eaf0f9;padding:4px;border-radius:9px}.segmented button{border:0;background:transparent;border-radius:6px;padding:8px 10px;color:#607086;font-size:11px;cursor:pointer}.segmented button.active{background:#fff;color:#1f4cb0;box-shadow:0 1px 4px #10203c1b;font-weight:750}.metric-cards{display:grid;grid-template-columns:repeat(3,1fr);gap:9px;margin:16px 0}.metric-card{border:1px solid #e0e6ef;border-radius:10px;padding:12px;background:#fff}.metric-card span{display:block;color:#8190a4;text-transform:uppercase;letter-spacing:.08em;font-size:9px;font-weight:800}.metric-card b{font:700 23px/1.3 Inter,sans-serif;color:#172b50}.metric-card small{display:block;color:#718097;font-size:10px}.score-chart{border-top:1px solid #e8edf4;padding:16px 2px 3px;display:grid;gap:12px}.bar-row{display:grid;grid-template-columns:135px 1fr 54px;gap:11px;align-items:center;font-size:11px;color:#56657a}.bar-track{height:12px;background:#edf1f7;border-radius:8px;overflow:hidden}.bar{height:100%;border-radius:8px;background:linear-gradient(90deg,#2854c6,#42bcb1);transition:width .45s cubic-bezier(.2,.8,.2,1)}.bar-row.compact .bar{background:linear-gradient(90deg,#91a7d4,#9bbdbb)}.bar-row strong{text-align:right;color:#20324e}.chart-note{font:11px/1.55 Inter,sans-serif!important;color:#77869a!important;margin:8px 0 0!important}.row-choice{margin:15px 0 12px;display:flex;align-items:center;gap:10px}.row-choice select{min-width:200px}.heatmap{overflow:auto}.heatmap table{min-width:640px;text-align:center}.heatmap th,.heatmap td{text-align:center;padding:8px 5px}.heatmap th:first-child,.heatmap td:first-child{text-align:left}.heat-cell{transition:opacity .15s,transform .15s}.heat-cell:hover{outline:2px solid #1f4eb6;outline-offset:-2px;transform:scale(1.035);z-index:1}.heat-row-muted{opacity:.22}.legend{display:flex;align-items:center;gap:5px;justify-content:flex-end;color:#8591a2;font:9px Inter,sans-serif;margin-top:8px}.legend i{display:block;width:15px;height:9px;border-radius:2px;background:#edf2fa}.legend i:nth-of-type(2){background:#bfd0f0}.legend i:nth-of-type(3){background:#7f9fe1}.legend i:nth-of-type(4){background:#2851ad}.js .static-confusion{display:none}details{border-top:1px solid var(--line);padding:13px 0}details summary{cursor:pointer;font:700 14px Inter,sans-serif;color:#233654}details[open] summary{margin-bottom:9px}.footer{border-top:1px solid var(--line);margin:40px 8px 0;padding:19px 0;color:#778499;font:11px Inter,sans-serif}.cite{font:12px Inter,sans-serif;font-weight:700;white-space:nowrap}.dark{color-scheme:dark;--bg:#0e1522;--paper:#151f2f;--ink:#e8edf7;--muted:#9ca9bb;--line:#2b384b;--blue:#8cadff;--blue2:#86a9fb;--pale:#1a2a46;--soft:#182335;--shadow:0 15px 50px #0003}.dark body{background:var(--bg);color:var(--ink)}.dark .rail nav a{color:#a2afc0}.dark .rail nav a.active{background:#1b2d4c;color:#d7e3ff}.dark .rail-bottom{background:var(--bg)}.dark .small-btn,.dark .table-scroll,.dark .explorer,.dark .heatmap-panel,.dark .metric-card{background:#151f2f;color:var(--ink)}.dark article p,.dark article li,.dark td,.dark .abstract p{color:#c8d1e0}.dark .abstract{border-color:var(--line)}.dark .metric-card b{color:#e8efff}.dark .controls select,.dark .row-choice select{background:#101a29;color:#e5edf9;border-color:#3b4a60}.dark .segmented{background:#101a29}.dark .segmented button{color:#adb9cb}.dark .segmented button.active{background:#273751;color:#dce6fb}.dark tr:nth-child(even) td{background:#192537}.dark details summary{color:#dbe5f5}.dark .chart-note,.dark .explorer-top p{color:#a6b2c3!important}.dark .abstract h2,.dark article h1,.dark article h2,.dark article h3{color:#f3f5fa}.dark .caption,.dark .pipeline-figure figcaption{color:#a4b0c1}
@media(max-width:920px){.layout{grid-template-columns:1fr;padding:14px 16px 60px;gap:16px}.rail{position:relative;top:auto;height:auto;border:0;padding:4px 0 9px;overflow:visible}.brand{margin-bottom:10px}.rail nav{display:flex;overflow:auto;gap:4px;padding-bottom:6px}.rail nav a{white-space:nowrap;padding:6px 9px}.rail nav a span{display:none}.progress-label,.progress,.rail-bottom{display:none}.main{max-width:none}.hero{padding:33px 26px}.controls{align-items:stretch}.segmented{margin-left:0}.layout{display:flex;flex-direction:column}.rail{order:0}.main{order:1}}@media(max-width:600px){.layout{padding:8px 10px 45px}.hero{padding:27px 21px;border-radius:15px}.hero h1{font-size:34px}.abstract{padding:24px 4px}.abstract p{font-size:15px}article{padding:4px}.explorer,.heatmap-panel{padding:16px}.controls{display:grid;grid-template-columns:1fr 1fr}.controls label select{min-width:0;width:100%}.segmented{grid-column:1/-1;display:grid;grid-template-columns:1fr 1fr 1fr}.segmented button{padding:7px 4px;font-size:10px}.metric-cards{grid-template-columns:1fr 1fr}.metric-card:last-child{grid-column:1/-1}.bar-row{grid-template-columns:95px 1fr 48px;gap:7px}}
</style></head><body><div class="layout"><aside class="rail"><div class="brand">FIELD STUDY<b>MOVE / SENSE</b></div><div class="progress-label"><span>Reading progress</span><strong id="progressPct">0%</strong></div><div class="progress"><span id="progressFill"></span></div><nav>__NAV__</nav><div class="rail-bottom"><button class="small-btn" id="themeToggle">◐ Theme</button><button class="small-btn" onclick="window.print()">Print paper</button></div></aside><main class="main"><header class="hero"><span class="eyebrow">FITNESS ACTIVITY CLASSIFICATION · RESEARCH PAPER</span><h1>__TITLE__</h1><p class="subtitle">__SUBTITLE__</p><div class="byline">__AUTHOR__</div><div class="hero-actions"><button onclick="document.querySelector('#abstract').scrollIntoView({behavior:'smooth'})">Read the abstract ↓</button><button onclick="document.querySelector('#results').scrollIntoView({behavior:'smooth'})">Explore results ↗</button><a class="download-button" href="Fitness_Activity_Classification_Research_Paper.docx" download>Download print version ↓</a></div></header><section class="abstract" id="abstract"><h2>Abstract</h2><p>__ABSTRACT__</p></section><article>__BODY__</article><div class="footer">Interactive reading edition · Wearable exercise benchmark results and camera coaching are presented with their separate evidence scopes.</div></main></div>
<script>
document.documentElement.classList.add('js');
const benchmark=__BENCHMARK__;
const models=['knn','tree'],modelNames={knn:'KNN',tree:'Decision Tree'},metricLabels={accuracy:'Accuracy',macro_f1:'Macro F1',macro_precision:'Macro precision',macro_recall:'Macro recall',class_f1:'Per exercise F1'};
const modelChoice=document.getElementById('modelChoice'),metricChoice=document.getElementById('metricChoice'),classChoice=document.getElementById('classChoice');
benchmark.classes.forEach(c=>classChoice.insertAdjacentHTML('beforeend',`<option value="${c}">${c.replaceAll('_',' ').replace(/\b\w/g,x=>x.toUpperCase())}</option>`));
function renderExplorer(){const selected=modelChoice.value==='both'?models:[modelChoice.value],metric=metricChoice.value,focus=classChoice.value;document.getElementById('classFilterLabel').style.display=metric==='class_f1'?'grid':'none';let rows=[];if(metric==='class_f1'){const classes=focus==='all'?benchmark.classes:[focus];selected.forEach(m=>classes.forEach(c=>rows.push({label:`${c.replaceAll('_',' ')} · ${modelNames[m]}`,value:benchmark.models[m].class_f1[c],model:m})));}else{selected.forEach(m=>rows.push({label:modelNames[m],value:benchmark.models[m].metrics[metric],model:m}));}const cards=selected.map(m=>`<div class="metric-card"><span>${modelNames[m]} · ${metricLabels[metric]}</span><b>${((metric==='class_f1'?(focus==='all'?benchmark.models[m].metrics.macro_f1:benchmark.models[m].class_f1[focus]):benchmark.models[m].metrics[metric])*100).toFixed(2)}%</b><small>${metric==='class_f1'?(focus==='all'?'macro F1 across six exercises':focus.replaceAll('_',' ')):metricLabels[metric]}</small></div>`);if(selected.length===2&&metric!=='class_f1'){const delta=(benchmark.models.knn.metrics[metric]-benchmark.models.tree.metrics[metric])*100;cards.push(`<div class="metric-card"><span>Difference · KNN vs tree</span><b>${delta>=0?'+':''}${delta.toFixed(2)} pp</b><small>percentage points on this held out split</small></div>`);}document.getElementById('metricCards').innerHTML=cards.join('');document.getElementById('scoreChart').innerHTML=rows.map(r=>`<div class="bar-row"><span>${r.label}</span><div class="bar-track"><div class="bar ${r.model==='tree'?'compact':''}" style="width:${r.value*100}%"></div></div><strong>${(r.value*100).toFixed(1)}%</strong></div>`).join('');document.getElementById('chartNote').textContent=metric==='class_f1'?'Per exercise F1, computed on the same 1,904 repetitions from six unseen participants.':'Scores are computed on the same 1,904 repetitions from six participants excluded from training.';}
modelChoice.addEventListener('change',renderExplorer);metricChoice.addEventListener('change',renderExplorer);classChoice.addEventListener('change',renderExplorer);document.getElementById('resetExplorer').addEventListener('click',()=>{modelChoice.value='knn';metricChoice.value='accuracy';classChoice.value='all';renderExplorer()});renderExplorer();
const short=benchmark.classes.map(c=>c.replaceAll('_',' ').replace(/\b\w/g,x=>x.toUpperCase())),choice=document.getElementById('activityChoice'),matrixModel=document.getElementById('matrixModel');benchmark.classes.forEach(c=>choice.insertAdjacentHTML('beforeend',`<option value="${c}">${c.replaceAll('_',' ').replace(/\b\w/g,x=>x.toUpperCase())}</option>`));
function heatmap(){const focus=choice.value,matrix=benchmark.models[matrixModel.value].confusion,max=Math.max(...matrix.flat());let html='<table><thead><tr><th>Actual ↓ / Predicted →</th>'+short.map(x=>`<th>${x}</th>`).join('')+'</tr></thead><tbody>';benchmark.classes.forEach((a,i)=>{html+=`<tr class="${focus!=='all'&&focus!==a?'heat-row-muted':''}"><th>${short[i]}</th>`;matrix[i].forEach((v,j)=>{const t=v/max,alpha=.05+.8*t;html+=`<td class="heat-cell" style="background:rgba(40,81,173,${alpha});color:${t>.48?'white':'#20324e'}" title="Actual ${short[i]}, predicted ${short[j]}: ${v} repetitions">${v}</td>`});html+='</tr>'});document.getElementById('heatmap').innerHTML=html+'</tbody></table>'}choice.addEventListener('change',heatmap);matrixModel.addEventListener('change',heatmap);heatmap();
const targets=[...document.querySelectorAll('article h1[id],article h2[id],article h3[id]')],links=[...document.querySelectorAll('[data-nav]')];const observer=new IntersectionObserver(entries=>{entries.forEach(e=>{if(e.isIntersecting){links.forEach(a=>a.classList.toggle('active',a.dataset.nav===e.target.id))}})},{rootMargin:'-10% 0px -78% 0px'});targets.forEach(t=>observer.observe(t));window.addEventListener('scroll',()=>{let max=document.documentElement.scrollHeight-innerHeight,p=max?scrollY/max:0;document.getElementById('progressFill').style.width=`${Math.max(0,Math.min(1,p))*100}%`;document.getElementById('progressPct').textContent=`${Math.round(p*100)}%`},{passive:true});document.getElementById('themeToggle').addEventListener('click',()=>{document.documentElement.classList.toggle('dark');localStorage.setItem('paperTheme',document.documentElement.classList.contains('dark')?'dark':'light')});if(localStorage.getItem('paperTheme')==='dark')document.documentElement.classList.add('dark');
</script></body></html>'''
def class_scores(key):
    scores={}
    for line in METRICS["models"][key]["classification_report"].splitlines():
        parts=line.split()
        if len(parts)==5 and parts[0] in METRICS["activities"]:
            scores[parts[0]]=float(parts[3])
    return scores
benchmark={"classes":METRICS["activities"],"models":{}}
for key in ("knn","tree"):
    benchmark["models"][key]={"metrics":{k:METRICS["models"][key][k] for k in ("accuracy","macro_f1","macro_precision","macro_recall")},"class_f1":class_scores(key),"confusion":METRICS["models"][key]["confusion_matrix"]}
html = html.replace("__BENCHMARK__", json.dumps(benchmark, separators=(",", ":"))).replace("__NAV__", nav).replace("__TITLE__", escape(title)).replace("__SUBTITLE__", escape(subtitle)).replace("__AUTHOR__", escape(author)).replace("__ABSTRACT__", escape(abstract_text)).replace("__BODY__", "\n".join(body))
OUTPUT.write_text(html, encoding="utf-8")
print(OUTPUT)
