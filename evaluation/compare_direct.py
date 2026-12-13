"""Compare two folders of direct-route runs, paired by crowd preset and seed.

Writes one HTML page with a summary table, a row per (crowd, seed) with each
side's outcome, failure mode, time and true clearance, links to each run's
replay.html, and both folders' diagnosis figures. Run evaluation.diagnose_direct
and evaluation.replay on both folders first to fill in modes and replays.

    python3 -m evaluation.compare_direct runs/direct-baseline runs/direct-fixed \\
        --labels Before After --out runs/direct-compare/index.html
"""
import argparse
from collections import Counter
import html
import json
import os
from pathlib import Path
import re

NAME = re.compile(r'direct-(.+)-(predictive|reactive)-s(\d+)-')
GOOD = {'goal'}


def collect(folder):
    runs = {}
    for metrics in sorted(folder.glob('*/metrics.json')):
        run = metrics.parent
        match = NAME.match(run.name)
        if not match:
            continue
        data = json.loads(metrics.read_text())
        diagnosis = run / 'diagnosis.json'
        mode = json.loads(diagnosis.read_text())['mode'] if diagnosis.exists() else ''
        runs[match.group(1), match.group(2), int(match.group(3))] = dict(
            run=run, outcome=data.get('outcome'), elapsed=data.get('elapsed_s'),
            clearance=data.get('min_clearance_m'), mode=mode)
    return runs


def cell(entry, page):
    if entry is None:
        return '<td colspan="4" class="na">not run</td>'
    link = os.path.relpath(entry['run'] / 'replay.html', page.parent)
    outcome = html.escape(str(entry['outcome']))
    css = 'ok' if entry['outcome'] in GOOD else 'bad'
    time = f"{entry['elapsed']:.0f} s" if entry['elapsed'] is not None else ''
    gap = f"{entry['clearance']:+.2f}" if entry['clearance'] is not None else ''
    replay = f'<a href="{html.escape(link)}">replay</a>' if (entry['run'] / 'replay.html').exists() else ''
    return (f'<td class="{css}">{outcome}</td><td>{html.escape(entry["mode"])}</td>'
            f'<td class="num">{time}</td><td class="num">{gap}</td><td>{replay}</td>')


def summary(runs):
    counts = Counter(entry['outcome'] for entry in runs.values())
    modes = Counter(entry['mode'] for entry in runs.values() if entry['mode'])
    goals = [e['elapsed'] for e in runs.values() if e['outcome'] in GOOD]
    gaps = [e['clearance'] for e in runs.values() if e['clearance'] is not None]
    return dict(runs=len(runs), goal=counts.get('goal', 0), collision=counts.get('collision', 0),
                other=len(runs) - counts.get('goal', 0) - counts.get('collision', 0),
                mean_goal_s=sum(goals) / len(goals) if goals else None,
                min_gap=min(gaps) if gaps else None, modes=dict(modes))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('--labels', nargs=2, default=('Before', 'After'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    page = args.out.resolve()
    page.parent.mkdir(parents=True, exist_ok=True)
    before, after = collect(args.before.resolve()), collect(args.after.resolve())
    keys = sorted(set(before) | set(after))
    a_label, b_label = (html.escape(label) for label in args.labels)

    rows = []
    for key in keys:
        crowd, mode, seed = key
        rows.append(f'<tr><td>{html.escape(crowd)}</td><td>{html.escape(mode)}</td><td class="num">{seed}</td>'
                    f'{cell(before.get(key), page)}{cell(after.get(key), page)}</tr>')
    totals = []
    for label, runs in ((a_label, before), (b_label, after)):
        s = summary(runs)
        mean = f"{s['mean_goal_s']:.0f} s" if s['mean_goal_s'] is not None else '–'
        gap = f"{s['min_gap']:+.2f} m" if s['min_gap'] is not None else '–'
        modes = ', '.join(f'{k}: {v}' for k, v in sorted(s['modes'].items(), key=lambda i: -i[1]))
        totals.append(f'<tr><td>{label}</td><td class="num">{s["runs"]}</td><td class="num">{s["goal"]}</td>'
                      f'<td class="num">{s["collision"]}</td><td class="num">{s["other"]}</td>'
                      f'<td class="num">{mean}</td><td class="num">{gap}</td><td>{html.escape(modes)}</td></tr>')
    figures = []
    for label, folder in ((a_label, args.before), (b_label, args.after)):
        image = folder.resolve() / 'diagnosis.png'
        index = folder.resolve() / 'replay_index.html'
        links = f' · <a href="{html.escape(os.path.relpath(index, page.parent))}">all replays</a>' \
            if index.exists() else ''
        if image.exists():
            figures.append(f'<figure><figcaption>{label}: runs that failed or came within 5 cm{links}'
                           f'</figcaption><img src="{html.escape(os.path.relpath(image, page.parent))}" '
                           f'alt="{label} diagnosis"></figure>')
        else:
            figures.append(f'<p>{label}: no failures to plot{links}</p>')

    document = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Direct route: {a_label} vs {b_label}</title>
<style>
  body {{ font: 15px/1.5 system-ui, sans-serif; margin: 2rem auto; max-width: 1100px; padding: 0 1rem;
          color: #1d2330; background: #fbfbfc; }}
  h1 {{ font-size: 1.5rem; margin-bottom: .25rem; }}
  p.lead {{ color: #4a5160; margin-top: 0; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 2rem; font-size: 14px; }}
  th, td {{ padding: .4rem .6rem; border-bottom: 1px solid #e3e6eb; text-align: left; }}
  th {{ background: #f1f3f6; font-weight: 600; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  td.ok {{ color: #0a7d5a; font-weight: 600; }}
  td.bad {{ color: #b3261e; font-weight: 600; }}
  td.na {{ color: #8a8f98; }}
  figure {{ margin: 1.5rem 0; }}
  figure img {{ width: 100%; border: 1px solid #e3e6eb; background: white; }}
  figcaption {{ font-weight: 600; margin-bottom: .5rem; }}
  a {{ color: #1f6fd1; }}
</style></head><body>
<h1>Direct route: {a_label} vs {b_label}</h1>
<p class="lead">Paired by crowd preset and seed. Clearance is the smallest true gap between the
robot body (radius 0.105 m) and an obstacle (radius 0.19 m) from Gazebo truth; slightly negative
values without a contact report are grazes. Failure modes come from
<code>python3 -m evaluation.diagnose_direct</code>.</p>
<h2>Summary</h2>
<table><tr><th>version</th><th>runs</th><th>goal</th><th>collision</th><th>other</th>
<th>mean time to goal</th><th>min clearance</th><th>modes</th></tr>
{''.join(totals)}</table>
<h2>Paired runs</h2>
<table><tr><th rowspan="2">crowd</th><th rowspan="2">controller</th><th rowspan="2">seed</th>
<th colspan="5">{a_label}</th><th colspan="5">{b_label}</th></tr>
<tr><th>outcome</th><th>mode</th><th>time</th><th>gap (m)</th><th></th>
<th>outcome</th><th>mode</th><th>time</th><th>gap (m)</th><th></th></tr>
{''.join(rows)}</table>
<h2>Failure diagnosis</h2>
{''.join(figures)}
</body></html>
"""
    page.write_text(document, encoding='utf-8')
    print(page)


if __name__ == '__main__':
    main()
