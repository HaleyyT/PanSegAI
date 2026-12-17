#!/usr/bin/env python3
"""Rebuild the public viewer from its aggregate summary; standard library only.

This renderer does not reproduce neural inference or private case-level audits.
Usage: python render_public_viewer.py --data summary.json --out rebuilt_viewer
"""
import argparse,csv,html,json,math,shutil
from pathlib import Path

def esc(x):return html.escape(str(x))
def number(x,signed=False):return f'{x:+.4f}' if signed else f'{x:.4f}'

CSS='''
:root{--ink:#21344c;--muted:#52677d;--teal:#208c90;--purple:#8167b7;--rose:#bd5e8f;--line:#d9e3ec;--paper:#fff;--wash:#f4f7fa;--gold:#a87c35}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:24px}body{margin:0;color:var(--ink);background:var(--wash);font:16px/1.65 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}a{color:#176f79;text-underline-offset:3px}a:hover{color:#0b4d55}button,a,summary{touch-action:manipulation}button:focus-visible,a:focus-visible,summary:focus-visible,[tabindex]:focus-visible{outline:3px solid #b387cf;outline-offset:4px}.shell{max-width:1200px;margin:auto;padding:0 32px}.masthead{background:white;border-bottom:1px solid var(--line)}.masthead .shell{display:flex;align-items:center;justify-content:space-between;gap:20px;min-height:78px;flex-wrap:wrap;padding-top:12px;padding-bottom:12px}.brand{font-size:24px;letter-spacing:-.7px;font-weight:760;text-decoration:none;color:var(--ink)}nav{display:flex;gap:22px;flex-wrap:wrap;font-size:14px}nav a{text-decoration:none}main{padding-bottom:54px}.intro{padding:46px 0 22px;max-width:920px}.kicker{font-size:14px;color:var(--muted);margin:0 0 12px}h1{font-size:clamp(31px,4.3vw,50px);line-height:1.14;letter-spacing:-1.5px;margin:0 0 20px;font-weight:750}h2{font-size:26px;letter-spacing:-.6px;line-height:1.25;margin:0 0 13px}h3{font-size:19px;line-height:1.35;margin:0 0 10px}p{margin:0 0 15px}.intro p:not(.kicker){font-size:18px;max-width:850px}.scope-note{border-left:4px solid var(--teal);padding:14px 20px;background:#e8f2f3;max-width:1020px}.scope-note p:last-child{margin:0}.controls{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;padding:20px 0}.filter-group{display:flex;gap:7px;align-items:center}.filter-label{font-weight:650;margin-right:8px}.filter-group button{font:inherit;font-size:14px;font-weight:650;padding:8px 17px;border:1px solid #c6d4df;background:white;color:var(--ink);border-radius:5px;cursor:pointer}.filter-group button[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:white}.controls small{color:var(--muted)}section{margin:32px 0 0;padding-top:8px}.section-deck{color:var(--muted);max-width:900px;margin-bottom:19px}.panel{background:var(--paper);border:1px solid var(--line);border-radius:9px;padding:22px 24px;margin:17px 0}.chart-scroll,.table-scroll{overflow:auto;max-width:100%;overscroll-behavior-x:contain}.chart-scroll svg{display:block;width:100%;min-width:830px;height:auto}.legend{display:flex;gap:24px;flex-wrap:wrap;font-size:14px;color:var(--muted);margin-bottom:7px}.legend b{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px}.legend .ct{background:var(--teal)}.legend .mri{background:var(--purple)}figcaption,.caption{font-size:14px;color:var(--muted);margin:10px 0 0}.hint{display:none;color:var(--muted);font-size:13px;margin:6px 0}.data-table{width:100%;min-width:890px;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}.data-table th,.data-table td{border-bottom:1px solid var(--line);padding:13px 12px;text-align:left;vertical-align:top}.data-table th{background:#eaf1f5;font-size:13px;font-weight:700}.data-table tbody tr:last-child td{border-bottom:0}.data-table td:first-child{min-width:195px;font-weight:650}.data-table .numeric{white-space:nowrap}.data-table .sub{display:block;color:var(--muted);font-size:12px;font-weight:400}.interval-note{color:var(--muted);font-size:12px;display:block}.label-ct{color:#176e72}.label-mri{color:#6c539f}.two-col{display:grid;grid-template-columns:1fr 1fr;gap:22px}.two-col .panel{margin:0}.two-col p:last-child{margin-bottom:0}.finding{font-size:17px;font-weight:650}.findings{border-top:1px solid var(--line);padding-top:22px;margin-top:22px}.detail-table{min-width:630px}details{margin-top:18px;background:white;border:1px solid var(--line);border-radius:7px;padding:15px 20px}summary{font-weight:650;cursor:pointer}details[open] summary{margin-bottom:15px}.methods{display:grid;grid-template-columns:1fr 1fr;gap:20px}.method{border-top:3px solid #b8d7d9;padding-top:14px}.method:nth-child(even){border-color:#cfc2e3}.method p{font-size:15px}.downloads{display:flex;gap:13px;flex-wrap:wrap;margin:17px 0}.downloads a{display:inline-block;background:white;border:1px solid #c9d8e2;border-radius:5px;padding:9px 14px;text-decoration:none;font-weight:600;font-size:14px}.sources{font-size:14px;columns:2;column-gap:32px;padding-left:20px}.sources li{margin-bottom:7px;break-inside:avoid}footer{background:#e9eff4;border-top:1px solid var(--line);padding:24px 0;color:var(--muted);font-size:13px}footer p{margin:0 0 8px}code{font-size:13px;background:#eef2f6;padding:2px 5px;overflow-wrap:anywhere}.skip{position:absolute;left:-10000px;top:8px}.skip:focus{left:12px;background:white;padding:10px;z-index:10}[hidden]{display:none!important}.table-title{margin:22px 0 10px}noscript{display:block;padding:10px;color:var(--muted)}
@media(max-width:760px){.shell{padding:0 18px}.masthead .shell{gap:9px}nav{gap:15px;font-size:13px}.intro{padding-top:28px}h1{letter-spacing:-.8px}.intro p:not(.kicker){font-size:16px}.panel{padding:17px 13px}.two-col,.methods{grid-template-columns:1fr}.two-col{gap:15px}.sources{columns:1}.hint{display:block}.controls{align-items:flex-start}.filter-group button{padding:8px 14px}h2{font-size:24px}.scope-note{padding:13px 15px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
@media print{body{background:white;font-size:10pt}.shell{max-width:none;padding:0}.masthead,nav,.controls,.downloads,.hint{display:none}h1{font-size:26pt}.intro{padding-top:0}.panel{break-inside:avoid;border-color:#aaa;padding:10px}.chart-scroll,.table-scroll{overflow:visible}.chart-scroll svg,.data-table{min-width:0;width:100%}.data-table{font-size:8pt}.data-table th,.data-table td{padding:5px}.methods,.two-col{gap:14px}footer{background:white}section{margin-top:20px}a{color:inherit;text-decoration:none}.sources{columns:1}}
'''

JS='''
(() => {
  const buttons = [...document.querySelectorAll('[data-filter]')];
  const live = document.getElementById('filter-status');
  function apply(mode) {
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.filter === mode)));
    document.querySelectorAll('[data-modality]:not(.chart-row)').forEach(el => {
      el.hidden = mode !== 'all' && el.dataset.modality.toLowerCase() !== mode;
    });
    document.querySelectorAll('svg[data-filter-chart]').forEach(svg => {
      let count = 0;
      svg.querySelectorAll('.chart-row').forEach(row => {
        const show = mode === 'all' || row.dataset.modality.toLowerCase() === mode;
        row.style.display = show ? '' : 'none';
        if (show) row.setAttribute('transform', `translate(0,${72 + 52 * count++})`);
      });
      const y = 72 + 52 * count - 12;
      svg.querySelector('.chart-axis').setAttribute('transform', `translate(0,${y})`);
      svg.querySelectorAll('[data-grid]').forEach(line => line.setAttribute('y2', String(y)));
      svg.setAttribute('viewBox', `0 0 1120 ${y + 74}`);
    });
    live.textContent = mode === 'all' ? 'Showing CT and MRI separately; no pooled result.' : `Showing ${mode.toUpperCase()} rows. Each cohort remains a separate comparison.`;
  }
  buttons.forEach(button => button.addEventListener('click', () => apply(button.dataset.filter)));
  apply('all');
})();
'''

def chart(rows,key):
    xmin,xmax=-.85,.65
    def x(v):return 365+(v-xmin)/(xmax-xmin)*440
    y=72+52*len(rows)-12
    bits=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 {y+74}" role="img" aria-labelledby="{key}-title {key}-desc" data-filter-chart="true">',f'<title id="{key}-title">Mean same-case Dice differences</title>',f'<desc id="{key}-desc">Each row is a separate cohort. Points show the nnU-Net minus TotalSegmentator mean difference. Bars show the recorded paired 95 percent interval only where specified. Hollow points and dashed bars identify the exploratory PedPanSeg interval.</desc>', '<g font-family="Arial,sans-serif" fill="#21344c">','<text x="18" y="25" font-size="14" font-weight="700">Cohort / reference</text><text x="860" y="25" font-size="14" font-weight="700">Mean delta and recorded interval</text>']
    for tick in [-.75,-.5,-.25,0,.25,.5]:
        colour='#8498ad' if tick==0 else '#e1e8ef'
        dash=' stroke-dasharray="4 4"' if tick==0 else ''
        bits.append(f'<line x1="{x(tick):.2f}" x2="{x(tick):.2f}" y1="43" y2="{y}" stroke="{colour}"{dash} data-grid="true"/>')
    for i,r in enumerate(rows):
        color='#208c90' if r['modality']=='CT' else '#8167b7'
        ci=r['paired_ci'];explore=r['ci_kind']=='exploratory'
        bits.append(f'<g class="chart-row" data-modality="{r["modality"]}" transform="translate(0,{72+i*52})"><text x="18" y="-2" font-size="15" font-weight="600">{esc(r["short_label"])}</text><text x="18" y="16" font-size="12" fill="#52677d">n = {r["n"]} matched cases</text>')
        if ci:
            dash=' stroke-dasharray="5 3"' if explore else ''
            bits.append(f'<line x1="{x(ci[0]):.2f}" x2="{x(ci[1]):.2f}" y1="0" y2="0" stroke="{color}" stroke-width="3"{dash}/><path d="M{x(ci[0]):.2f},-6v12M{x(ci[1]):.2f},-6v12" stroke="{color}" stroke-width="2"/>')
        fill='white' if explore else color
        bits.append(f'<circle cx="{x(r["delta"]):.2f}" cy="0" r="5.5" fill="{fill}" stroke="{color}" stroke-width="2"/>')
        interval=(f'[{ci[0]:+.4f}, {ci[1]:+.4f}]'+(' exploratory' if explore else '')) if ci else 'descriptive; no CI'
        bits.append(f'<text x="860" y="-2" font-size="15" font-weight="600">{r["delta"]:+.4f}</text><text x="860" y="16" font-size="12" fill="#52677d">{esc(interval)}</text></g>')
    bits.append(f'<g class="chart-axis" transform="translate(0,{y})">')
    for tick in [-.75,-.5,-.25,0,.25,.5]:
        label='0' if tick==0 else f'{tick:+.2f}'
        bits.append(f'<text x="{x(tick):.2f}" y="26" text-anchor="middle" font-size="12" fill="#52677d">{label}</text>')
    bits.append('<text x="585" y="55" text-anchor="middle" font-size="13">Paired mean Dice difference (nnU-Net minus TotalSegmentator)</text></g></g></svg>')
    return ''.join(bits)

def intervals(r):
    ci=r['paired_ci']
    if ci is None:return '<span class="interval-note">Descriptive; no CI</span>'
    tag='Exploratory, within-stratum' if r['ci_kind']=='exploratory' else 'Conditional paired 95% CI'
    return f'<span class="interval-note">[{ci[0]:+.4f}, {ci[1]:+.4f}]<br>{esc(tag)}</span>'

def results_table(rows,kind):
    body=[]
    for r in rows:
        sub=r['reference'] if kind=='research' else r['checkpoint_description']
        body.append(f'<tr data-modality="{r["modality"]}"><td class="label-{r["modality"].lower()}">{esc(r["label"])}<span class="sub">{esc(sub)}</span></td><td>{r["n"]}</td><td class="numeric">{r["nnunet"]["mean_dice"]:.4f}</td><td class="numeric">{r["comparator"]["mean_dice"]:.4f}</td><td class="numeric"><strong>{r["delta"]:+.4f}</strong>{intervals(r)}</td></tr>')
    return '<div class="table-scroll" role="region" aria-label="'+esc(kind)+' result table" tabindex="0"><table class="data-table"><thead><tr><th>Cohort / model scope</th><th>Matched n</th><th>nnU-Net</th><th>TotalSegmentator</th><th>Paired difference</th></tr></thead><tbody>'+''.join(body)+'</tbody></table></div>'

def failure_table(rows):
    body=[]
    for r in rows:
        a,b=r['nnunet'],r['comparator']
        body.append(f'<tr data-modality="{r["modality"]}"><td>{esc(r["short_label"])}</td><td>{r["n"]} / {r["n"]}</td><td>{a["technical_or_unattempted"]} / {b["technical_or_unattempted"]}</td><td>{a["empty"]} / {b["empty"]}</td><td>{a["nonempty_zero"]} / {b["nonempty_zero"]}</td></tr>')
    return '<div class="table-scroll" role="region" aria-label="Research failure accounting" tabindex="0"><table class="data-table"><thead><tr><th>Research cohort / view</th><th>Scored pairs / expected</th><th>Technical / unattempted<br><span class="sub">nnU-Net / comparator</span></th><th>Empty masks<br><span class="sub">nnU-Net / comparator</span></th><th>Nonempty, zero overlap<br><span class="sub">nnU-Net / comparator</span></th></tr></thead><tbody>'+''.join(body)+'</tbody></table></div>'

def render(data,out):
    rows=data['research'];delivered=data['delivered']
    assert len(rows)==8 and len(delivered)==2
    assert len({r['key'] for r in rows+delivered})==10
    for r in rows+delivered:
        assert r['modality'] in ['CT','MRI'] and r['n']>0
        assert abs(r['nnunet']['mean_dice']-r['comparator']['mean_dice']-r['delta'])<1e-12
        assert r['paired_ci'] is None or (len(r['paired_ci'])==2 and r['paired_ci'][0]<=r['paired_ci'][1])
    ct=data['ct_reference_analysis'];ped=data['ped_strata'];views=data['cystx_views']
    extra=''.join(f'<tr><td>{esc(v["label"])}</td><td>{v["n"]}</td><td>{v["nnunet_mean"]:.4f}</td><td>{v["comparator_mean"]:.4f}</td><td>{v["delta"]:+.4f}<span class="interval-note">[{v["paired_ci"][0]:+.4f}, {v["paired_ci"][1]:+.4f}] conditional</span></td></tr>' for v in views)
    strata=''.join(f'<tr><td>{esc(s["label"])}</td><td>{s["n"]}</td><td>{s["nnunet_mean"]:.4f}</td><td>{s["comparator_mean"]:.4f}</td><td>{s["delta"]:+.4f}</td></tr>' for s in ped)
    sources=''.join(f'<li><a href="{esc(s["url"])}">{esc(s["label"])}</a></li>' for s in data['sources'])
    page=f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="PanSegAI verified paired evaluation summary: CT and MRI research ensembles, delivered checkpoints, failure accounting and methodological limits."><title>PanSegAI | Paired evaluation evidence</title><link rel="stylesheet" href="viewer.css"><script src="viewer.js" defer></script></head>
<body><a class="skip" href="#main">Skip to results</a><header class="masthead"><div class="shell"><a class="brand" href="#main">PanSegAI</a><nav aria-label="Evidence navigation"><a href="#research">Research</a><a href="#delivered">Delivered models</a><a href="#failure">Failures</a><a href="#methods">Methods</a><a href="#reproduce">Reproduce</a></nav></div></header>
<main id="main" class="shell"><div class="intro"><p class="kicker">Paired evaluation evidence · Updated {esc(data['display_date'])}</p><h1>Performance depends on the dataset.</h1><p>Seven research cohorts, with a secondary CPTAC reference view, and separate tests of the exact delivered CT and MRI checkpoints. Every comparison pairs both models on the same cases.</p></div>
<div class="scope-note"><p><strong>How to read the scores.</strong> Dice measures mask–reference overlap from 0 to 1; higher is better. Delta is nnU-Net minus TotalSegmentator. A positive delta favours nnU-Net. Each cohort stands alone; there is no pooled performance estimate.</p></div>
<div class="controls"><div class="filter-group" role="group" aria-label="Filter modality"><span class="filter-label">View</span><button type="button" data-filter="all" aria-pressed="true">CT + MRI</button><button type="button" data-filter="ct" aria-pressed="false">CT</button><button type="button" data-filter="mri" aria-pressed="false">MRI</button></div><small id="filter-status" aria-live="polite">Showing CT and MRI separately; no pooled result.</small></div><noscript>All results are shown below. JavaScript is used only for the optional modality filter.</noscript>
<section id="research"><h2>Research ensemble comparisons</h2><p class="section-deck">Original frozen three-fold nnU-Net ensembles versus the pinned TotalSegmentator comparator. These are research results, distinct from the selected single checkpoints delivered in the application.</p>
<figure class="panel"><div class="legend"><span><b class="ct"></b>CT</span><span><b class="mri"></b>MRI</span><span>Hollow point + dashed bar: exploratory PedPanSeg interval</span></div><div class="chart-scroll" role="region" aria-label="Research paired difference chart" tabindex="0">{chart(rows,'research')}</div><figcaption>Points show paired mean differences. Bars show the recorded conditional paired 95% interval where specified. AMOS and CPTAC retain descriptive profiles without intervals. PedPanSeg’s primary result is descriptive; its supplementary interval is exploratory. These rows are not controlled comparisons between datasets.</figcaption></figure>
<p class="hint">On a small screen, scroll charts and tables sideways to inspect all columns.</p>{results_table(rows,'research')}<p class="caption">CPTAC union and gland-only rows reuse the same 42 prediction pairs. They are reference-sensitivity views, not two independent cohorts.</p></section>
<section class="two-col findings"><div class="panel" id="ct-review" data-modality="CT"><h3>CT: the external ranking reverses</h3><p class="finding">The ensemble trailed on AMOS CT, but led on the CPTAC follow-up.</p><p>AMOS uses its released pancreas annotation. CPTAC provides pancreas and tumour annotations and publisher-curated portal-venous CT. The union reference is closer to the ensemble’s training target; the gland-only sensitivity reuses the same predictions.</p><p>The observed deltas were −0.1488 on AMOS, +0.0587 on CPTAC union and +0.0510 on gland-only. Acquisition, case mix and annotation differ together. Target compatibility matters, but this comparison does not isolate the cause of the reversal.</p><p>CPTAC was selected after reviewing AMOS outcomes. Its 42 cases were fixed before prediction, and the 49 MSD-derived cases in its source release were excluded. It complements the original AMOS test.</p></div>
<div class="panel" id="mri-review" data-modality="MRI"><h3>MRI: transfer varies by source</h3><p class="finding">The ensemble led on the T2 cohorts; every AMOS MRI prediction had zero overlap.</p><p>Cyst-X remains the main acquisition-matched external MRI comparison. PedPanSeg adds a single-centre paediatric T2 follow-up with a fixed 28-control / 28-pancreatitis mix; its population differs from adult development data.</p><p>All 51 AMOS MRI cases were scored: 22 predictions were empty and 29 were nonempty with zero overlap. Image/reference identity, label mapping, geometry and scoring checks did not reproduce a pairing or gross-alignment defect.</p><p>The exact released AMOS sequences remain unverified. Acquisition incompatibility is possible, not an established cause. Better results on other T2 sources do not prove why AMOS failed.</p></div></section>
<section id="delivered"><h2>Exact delivered checkpoints</h2><p class="section-deck">CT200 fold 0 and MRI baseline fold 1, evaluated without retraining on the locked internal cohorts. Both use the already verified, unchanged TotalSegmentator arm. These reuse the internal cases, so their counts must not be added to the research cohort counts.</p>
<figure class="panel"><div class="chart-scroll" role="region" aria-label="Delivered checkpoint paired difference chart" tabindex="0">{chart(delivered,'delivered')}</div><figcaption>Recorded conditional paired intervals for the exact packaged checkpoints on Kaggle GPU. The editor date pin and evaluator package versions were verified; the saved metadata did not expose the actual execution-image digest. These results do not establish Windows CPU equivalence, clean installation, physical-offline use or client acceptance.</figcaption></figure>{results_table(delivered,'delivered')}</section>
<section id="failure"><h2>Failure accounting stays visible</h2><p class="section-deck">Counts below are nnU-Net / comparator. A successfully produced empty prediction receives Dice 0. Technical failures remain unknown and would block a complete comparison; they are not discarded or assigned zero.</p>{failure_table(rows)}
<details><summary>Boundary metrics and complete-case denominators</summary><p>HD95 measures boundary distance in millimetres. Lower is better. The original evaluator uses pooled bidirectional 6-connected voxel-boundary distances on the orthogonal native grid. When an empty mask makes HD95 undefined, the defined-case denominator remains visible; undefined distances are not silently treated as finite values.</p><div class="table-scroll" tabindex="0" role="region" aria-label="HD95 denominators"><table class="data-table detail-table"><thead><tr><th>Research cohort / view</th><th>nnU-Net HD95 mean / defined n</th><th>Comparator HD95 mean / defined n</th></tr></thead><tbody>{''.join('<tr data-modality="'+r['modality']+'"><td>'+esc(r['short_label'])+'</td><td>'+number(r['nnunet']['hd95_mean'])+' mm · '+str(r['nnunet']['hd95_defined_n'])+'/'+str(r['n'])+'</td><td>'+number(r['comparator']['hd95_mean'])+' mm · '+str(r['comparator']['hd95_defined_n'])+'/'+str(r['n'])+'</td></tr>' for r in rows)}</tbody></table></div></details>
<details data-modality="CT"><summary>CPTAC trade-offs and paired reliability</summary><p>On the primary union reference, mean recall was {ct['recall'][0]:.4f} / {ct['recall'][1]:.4f}, while precision was {ct['precision'][0]:.4f} / {ct['precision'][1]:.4f}. The ensemble missed less reference tissue on average but marked more tissue outside it. A higher Dice therefore comes with a precision trade-off.</p><p>AMOS CT had 55 nnU-Net wins, 204 losses and one tie. CPTAC union had 27 wins and 15 losses; gland-only had 26 wins and 16 losses. Paired distributions describe variation, not a universal winner.</p><p>Post-hoc leave-one-pair-out mean-difference ranges were {ct['amos_leave_one_out'][0]:+.4f} to {ct['amos_leave_one_out'][1]:+.4f} for AMOS and {ct['cptac_leave_one_out'][0]:+.4f} to {ct['cptac_leave_one_out'][1]:+.4f} for CPTAC union. Their signs persisted under each single omission. These influence ranges are not confidence intervals and do not replace the full-cohort means.</p></details>
<details data-modality="MRI"><summary>Cyst-X sensitivity and centre views</summary><p>The fixed 168-case sensitivity and IU/EMC views reuse the original 173 predictions. They are not extra inference cohorts or independent replications. Conditional intervals and the unwaived comparator runtime deviation remain attached.</p><div class="table-scroll" tabindex="0" role="region" aria-label="Cyst-X sensitivity views"><table class="data-table detail-table"><thead><tr><th>View</th><th>n</th><th>nnU-Net</th><th>Comparator</th><th>Delta / interval</th></tr></thead><tbody>{extra}</tbody></table></div></details>
<details data-modality="MRI"><summary>PedPanSeg strata and exploratory interval</summary><p>The cohort contains 28 controls and 28 pancreatitis cases. This fixed balance is an analytic design, not a prevalence estimate. The primary frozen profile is descriptive. A separate plan fixed before outputs specifies a supplementary within-stratum case-paired percentile bootstrap: 10,000 draws, seed 20261104.</p><div class="table-scroll" tabindex="0" role="region" aria-label="PedPanSeg source strata"><table class="data-table detail-table"><thead><tr><th>Source stratum</th><th>n</th><th>nnU-Net</th><th>Comparator</th><th>Paired delta</th></tr></thead><tbody>{strata}</tbody></table></div><p class="caption">This interval is conditional on fitted models, released-case independence, a single centre and the fixed balance. Patient independence is unverified. The two strata do not create a multicentre validation.</p></details>
<details data-modality="MRI"><summary>What the AMOS MRI investigation established</summary><p>The evaluation maps source pancreas label 10 to binary foreground 1. This is reference-label conversion, not a requirement to teach a model a dataset’s label number. Synthetic mapping checks passed.</p><p>The bounded local probability diagnostic used two AMOS examples and one T2 development control. Logits/probabilities were finite and native-space argmax/export checks passed. The two AMOS examples retained zero overlap; the control could have been training-exposed. Its CPU runtime differed from the original GPU run, so it is neither exact-runtime replication nor held-out efficacy evidence.</p><p>No score-driven threshold, mask, source-header or eligibility repair was adopted. The original failure remains reported. A later input-compatibility guard does not repair those historical predictions.</p></details></section>
<section id="methods"><h2>What was tested, how, and why</h2><div class="methods"><div class="method"><h3>Fix the comparison before scoring</h3><p>Use the frozen cohort, model, target mapping and evaluation contract. Bind case/source/reference identities, prediction records and package versions. No eligibility or threshold is changed to improve final results.</p></div><div class="method"><h3>Pair the same cases</h3><p>Subtract comparator Dice from nnU-Net Dice on each matched scan before averaging. Check complete expected membership and TP/FP/FN arithmetic. Do not average incompatible cohort means or intersect only successful outputs.</p></div><div class="method"><h3>Preserve the registered uncertainty</h3><p>Internal and Cyst-X intervals retain their original conditional group-bootstrap definitions. AMOS and CPTAC remain descriptive. PedPanSeg’s supplementary interval is explicitly exploratory; no common uncertainty claim is imposed on every row.</p></div><div class="method"><h3>Keep execution qualifications</h3><p>AMOS CT preserves 223 reused scored baseline predictions, 37 previously unknown histories and four authorised continuation budgets. Its recorded setting/image deviations and the MRI comparator image deviations remain unwaived. Complete accounting is not retrospective approval of a clean controlled runtime.</p></div></div><p class="caption">Patient linkage, comparator-pretraining exposure and transport to a future hospital remain unverified. The MRI follow-ups do not isolate the cause of the AMOS failure; CPTAC does not isolate label or acquisition effects.</p></section>
<section id="reproduce"><h2>Reproduce the public view</h2><p>This export contains aggregate results and numerical charts only. Its data and renderer can rebuild this view without sign-in. It contains no medical images, case-level identifiers, source/prediction hashes, model weights or internal handover downloads.</p><div class="downloads"><a href="summary.csv" download>Aggregate results CSV</a><a href="summary.json" download>Aggregate summary JSON</a><a href="render_public_viewer.py" download>Viewer renderer</a><a href="README.md">Reproduction notes</a></div><p><code>python render_public_viewer.py --data summary.json --out rebuilt_viewer</code></p><p>Rebuilding this page from aggregates is different from independently replaying the statistics or rerunning segmentation. The private course artifact retains the original per-case tables, contracts, audit records, full analysis code and controlled-input instructions.</p><h3 class="table-title">Sources and original records</h3><p class="caption">Original project/Kaggle links can require authorised course access; the result tables above remain readable without those accounts.</p><ul class="sources">{sources}</ul></section>
</main><footer><div class="shell"><p><strong>PanSegAI · COMP3888_TH10_03_P35.</strong> Evaluation preparation, analysis and reproducibility by Haley Tran with shared team execution and review; original training, predictor and software contributions retain their recorded attribution.</p><p>Research evidence, not clinical validation. Aggregate numerical summary; no new model inference was performed for this update.</p></div></footer></body></html>'''
    out.mkdir(parents=True,exist_ok=True)
    (out/'index.html').write_text(page)
    (out/'viewer.css').write_text(CSS)
    (out/'viewer.js').write_text(JS)
    (out/'summary.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    fields=['scope','cohort','reference','n','nnunet_mean_dice','comparator_mean_dice','mean_paired_delta','paired_95ci_low','paired_95ci_high','interval_kind','nnunet_empty','comparator_empty','nnunet_nonempty_zero_overlap','comparator_nonempty_zero_overlap','execution_qualification','interval_scope','scope_limits']
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for group,items in [('research_ensemble',rows),('delivered_checkpoint',delivered)]:
            for r in items:
                ci=r['paired_ci']
                w.writerow(dict(zip(fields,[group,r['label'],r['reference'],r['n'],r['nnunet']['mean_dice'],r['comparator']['mean_dice'],r['delta'],ci[0] if ci else '',ci[1] if ci else '',r['ci_kind'],r['nnunet']['empty'],r['comparator']['empty'],r['nnunet']['nonempty_zero'],r['comparator']['nonempty_zero'],r['execution_qualification'],r['interval_scope'],r['scope_limits']])))
    source=Path(__file__).resolve();dest=out/'render_public_viewer.py'
    if source!=dest:shutil.copy2(source,dest)
    (out/'README.md').write_text('''# PanSegAI aggregate paired-evaluation viewer

Open index.html locally or serve this folder with a static host. This is an aggregate numerical summary, not clinical validation. Google Drive previews the companion PDF; download and extract the ZIP to open the interactive HTML.

## Rebuild

Python 3.11/3.12, standard library only:

    python render_public_viewer.py --data summary.json --out rebuilt_viewer

This recreates the presentation from the published aggregates, not neural inference or independent case-level statistics. The controlled course artifact contains the full score/contract evidence and its separate replay environment. Original conditional intervals and the exploratory PedPanSeg interval are copied from their verified records, not recomputed by this renderer.

## Scope

Seven research cohorts, with a second CPTAC reference view reusing the same 42 prediction pairs. Exact delivered CT200 fold-0 and MRI baseline fold-1 evaluations are separate and reuse the locked internal scans. There is no pooled mean or unique-patient claim. Failed and qualified outcomes remain visible. All displayed comparisons have complete scored accounting; a technical failure would remain unknown rather than become Dice zero.

Only this allowlisted folder is intended for public sharing. Never deploy its private parent folder. The summary contains no clinical image panels, case IDs, per-case source/prediction hashes, model weights, credentials, internal run files or old pending-work handovers. Original source and project access controls still apply to external links. The original private course artifact and its medical inputs remain access-controlled.
''')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    render(json.loads(a.data.read_text()),a.out)
    print('Rebuilt aggregate viewer; no model, private-input or network access.')

if __name__=='__main__':main()
