from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "sentiment-agent-qlora" / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


PROMPTS = ["naive", "rules", "json", "few-shot", "hidden-CoT"]
ACC = {
    "3B base": [92.17, 91.63, 92.70, 89.50, 92.57],
    "3B LoRA": [94.53, 94.67, 94.60, 94.33, 94.67],
    "14B base": [90.62, 91.74, 92.90, 87.88, 92.28],
    "14B LoRA": [96.12, 95.63, 95.90, 95.94, 96.13],
}


def svg(name, body, width=980, height=560):
    text = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<defs>
  <linearGradient id="blueGrad" x1="0" x2="0" y1="0" y2="1">
    <stop offset="0%" stop-color="#3b82f6"/>
    <stop offset="100%" stop-color="#1d4ed8"/>
  </linearGradient>
  <linearGradient id="orangeGrad" x1="0" x2="0" y1="0" y2="1">
    <stop offset="0%" stop-color="#f59e0b"/>
    <stop offset="100%" stop-color="#d97706"/>
  </linearGradient>
  <linearGradient id="greenGrad" x1="0" x2="0" y1="0" y2="1">
    <stop offset="0%" stop-color="#22c55e"/>
    <stop offset="100%" stop-color="#15803d"/>
  </linearGradient>
  <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
    <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#64748b" flood-opacity="0.20"/>
  </filter>
</defs>
<rect width="100%" height="100%" fill="#f8fafc"/>
<style>
text {{ font-family: Arial, 'Microsoft YaHei', sans-serif; fill: #0f172a; }}
.title {{ font-size: 27px; font-weight: 700; }}
.subtitle {{ font-size: 16px; fill: #475569; }}
.axis {{ font-size: 15px; fill: #475569; }}
.label {{ font-size: 15px; fill: #334155; }}
.value {{ font-size: 15px; font-weight: 700; fill: #0f172a; }}
.grid {{ stroke: #dbe3ee; stroke-width: 1; }}
.card {{ fill: #ffffff; stroke: #e2e8f0; stroke-width: 1; filter: url(#shadow); }}
</style>
{body}
</svg>
"""
    (FIG_DIR / name).write_text(text, encoding="utf-8")


def y(v, ymin, ymax, top, bottom):
    return bottom - (v - ymin) / (ymax - ymin) * (bottom - top)


def draw_axes(parts, left, top, right, bottom, ymin, ymax, step):
    tick = ymin
    while tick <= ymax + 1e-9:
        yy = y(tick, ymin, ymax, top, bottom)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-10}" y="{yy+4:.1f}" text-anchor="end" class="axis">{tick:g}</text>')
        tick += step
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#334155"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#334155"/>')


def bar_protocol():
    labels = ["14B direct\\nreparsed", "14B p0\\nnaive", "14B p2\\nJSON baseline", "3B p2\\n3000 baseline"]
    vals = [90.05, 90.62, 92.90, 92.70]
    fills = ["#94a3b8", "url(#blueGrad)", "url(#greenGrad)", "url(#orangeGrad)"]
    width, height = 980, 560
    left, top, right, bottom = 110, 95, 910, 440
    parts = [
        '<rect x="35" y="25" width="910" height="495" rx="18" class="card"/>',
        f'<text x="{width/2}" y="58" text-anchor="middle" class="title">14B baseline after offline normalization and prompt evaluation</text>',
        f'<text x="{width/2}" y="80" text-anchor="middle" class="subtitle">Saved raw base outputs are normalized without rerunning model inference; prompt baselines are shown for comparison.</text>',
    ]
    draw_axes(parts, left, top, right, bottom, 88, 96, 1)
    gap = 38
    bw = (right - left - gap * (len(vals) - 1)) / len(vals)
    for i, (lab, val, fill) in enumerate(zip(labels, vals, fills)):
        x = left + i * (bw + gap)
        yy = y(val, 55, 100, top, bottom)
        parts.append(f'<rect x="{x:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{bottom-yy:.1f}" rx="7" fill="{fill}"/>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{yy-10:.1f}" text-anchor="middle" class="value">{val:.2f}%</text>')
        for j, line in enumerate(lab.split("\\n")):
            parts.append(f'<text x="{x+bw/2:.1f}" y="{bottom+26+j*15}" text-anchor="middle" class="axis">{line}</text>')
    parts.append('<text x="55" y="270" transform="rotate(-90 55 270)" text-anchor="middle" class="axis">Accuracy (%)</text>')
    svg("v8_fig01_protocol_baseline.svg", "\n".join(parts), width, height)


def prompt_heatmap():
    rows = list(ACC.keys())
    width, height = 980, 560
    x0, y0, cw, ch = 210, 120, 135, 70
    vals = [v for row in ACC.values() for v in row]
    vmin, vmax = min(vals), max(vals)
    parts = [
        '<rect x="35" y="25" width="910" height="490" rx="18" class="card"/>',
        f'<text x="{width/2}" y="60" text-anchor="middle" class="title">Prompt-template performance heatmap</text>',
        f'<text x="{width/2}" y="82" text-anchor="middle" class="subtitle">Rows are model stages; columns are prompt designs. The heatmap avoids duplicating the line-chart view.</text>',
    ]
    for j, p in enumerate(PROMPTS):
        parts.append(f'<text x="{x0+j*cw+cw/2}" y="{y0-18}" text-anchor="middle" class="axis">{p}</text>')
    for i, row in enumerate(rows):
        parts.append(f'<text x="{x0-18}" y="{y0+i*ch+ch/2+5}" text-anchor="end" class="axis">{row}</text>')
        for j, val in enumerate(ACC[row]):
            t = (val - vmin) / (vmax - vmin)
            r = int(240 - 130 * t)
            g = int(248 - 95 * t)
            b = int(255 - 30 * t)
            parts.append(f'<rect x="{x0+j*cw}" y="{y0+i*ch}" width="{cw-4}" height="{ch-4}" rx="8" fill="rgb({r},{g},{b})"/>')
            parts.append(f'<text x="{x0+j*cw+cw/2}" y="{y0+i*ch+ch/2+5}" text-anchor="middle" class="value">{val:.2f}</text>')
    parts.append(f'<text x="{x0}" y="{y0+len(rows)*ch+34}" class="subtitle">Color scale: lighter = lower score, darker = higher score; metric is accuracy (%).</text>')
    svg("v8_fig02_prompt_heatmap.svg", "\n".join(parts), width, height)


def step_bars(filename, title, labels, vals, ymin, ymax, colors):
    width, height = 980, 560
    left, top, right, bottom = 105, 95, 910, 405
    parts = [
        '<rect x="35" y="25" width="910" height="490" rx="18" class="card"/>',
        f'<text x="{width/2}" y="60" text-anchor="middle" class="title">{title}</text>',
    ]
    draw_axes(parts, left, top, right, bottom, ymin, ymax, 1 if ymax - ymin <= 10 else 5)
    n, gap = len(vals), 22
    bw = (right - left - gap * (n - 1)) / n
    for i, (lab, val) in enumerate(zip(labels, vals)):
        x = left + i * (bw + gap)
        yy = y(val, ymin, ymax, top, bottom)
        parts.append(f'<rect x="{x:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{bottom-yy:.1f}" rx="7" fill="{colors[i]}"/>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{yy-9:.1f}" text-anchor="middle" class="value">{val:.2f}</text>')
        for j, line in enumerate(lab.split("\\n")):
            parts.append(f'<text x="{x+bw/2:.1f}" y="{bottom+50+j*15}" text-anchor="middle" class="axis">{line}</text>')
        if i > 0:
            delta = val - vals[i - 1]
            badge_x = x + bw / 2 - 43
            badge_y = bottom + 10
            parts.append(f'<rect x="{badge_x:.1f}" y="{badge_y:.1f}" width="86" height="22" rx="11" fill="#ffffff" stroke="#cbd5e1"/>')
            parts.append(f'<text x="{x+bw/2:.1f}" y="{badge_y+15:.1f}" text-anchor="middle" class="label">Δ {delta:+.2f}pp</text>')
    parts.append('<text x="55" y="265" transform="rotate(-90 55 265)" text-anchor="middle" class="axis">Accuracy (%)</text>')
    svg(filename, "\n".join(parts), width, height)


def reflection_accounting():
    labels = ["triggered", "changed", "corrected", "harmed"]
    base = [2785, 910, 582, 36]
    ft = [2426, 93, 39, 58]
    width, height = 980, 560
    left, top, right, bottom = 110, 95, 910, 430
    parts = [
        '<rect x="35" y="25" width="910" height="490" rx="18" class="card"/>',
        f'<text x="{width/2}" y="60" text-anchor="middle" class="title">Reflection accounting on 14B full evaluation</text>',
        f'<text x="{width/2}" y="82" text-anchor="middle" class="subtitle">After LoRA, fewer corrections remain; harmful over-corrections can dominate the marginal gain.</text>',
    ]
    draw_axes(parts, left, top, right, bottom, 0, 3000, 500)
    group_w = (right - left) / len(labels)
    bw = 42
    for i, lab in enumerate(labels):
        cx = left + group_w * i + group_w / 2
        for k, (name, vals, fill) in enumerate([("base", base, "url(#blueGrad)"), ("LoRA", ft, "url(#orangeGrad)")]):
            x = cx - bw - 8 + k * (bw + 16)
            yy = y(vals[i], 0, 3000, top, bottom)
            parts.append(f'<rect x="{x:.1f}" y="{yy:.1f}" width="{bw}" height="{bottom-yy:.1f}" rx="5" fill="{fill}"/>')
            parts.append(f'<text x="{x+bw/2:.1f}" y="{yy-8:.1f}" text-anchor="middle" class="label">{vals[i]}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{bottom+28}" text-anchor="middle" class="axis">{lab}</text>')
    parts.append('<rect x="720" y="105" width="14" height="14" fill="url(#blueGrad)"/><text x="742" y="117" class="legend">14B base</text>')
    parts.append('<rect x="720" y="128" width="14" height="14" fill="url(#orangeGrad)"/><text x="742" y="140" class="legend">14B LoRA</text>')
    svg("v8_fig05_reflection_accounting.svg", "\n".join(parts), width, height)


def confusion_side_by_side():
    cms = {
        "3B LoRA / 3000": [[1499, 79], [82, 1340]],
        "14B LoRA / 8677": [[4387, 146], [184, 3960]],
    }
    width, height = 980, 560
    parts = [
        '<rect x="35" y="25" width="910" height="490" rx="18" class="card"/>',
        f'<text x="{width/2}" y="60" text-anchor="middle" class="title">Confusion matrices after LoRA fine-tuning</text>',
    ]
    for ci, (title, cm) in enumerate(cms.items()):
        x0 = 145 + ci * 420
        y0 = 145
        cell = 130
        maxv = max(max(r) for r in cm)
        parts.append(f'<text x="{x0+cell}" y="110" text-anchor="middle" class="value">{title}</text>')
        parts.append(f'<text x="{x0+cell/2}" y="{y0-16}" text-anchor="middle" class="axis">pred neg</text>')
        parts.append(f'<text x="{x0+cell*1.5}" y="{y0-16}" text-anchor="middle" class="axis">pred pos</text>')
        parts.append(f'<text x="{x0-15}" y="{y0+cell/2+5}" text-anchor="end" class="axis">true neg</text>')
        parts.append(f'<text x="{x0-15}" y="{y0+cell*1.5+5}" text-anchor="end" class="axis">true pos</text>')
        for i in range(2):
            for j in range(2):
                v = cm[i][j]
                t = v / maxv
                r = int(238 - 140 * t)
                g = int(246 - 95 * t)
                b = 255
                parts.append(f'<rect x="{x0+j*cell}" y="{y0+i*cell}" width="{cell-3}" height="{cell-3}" rx="8" fill="rgb({r},{g},{b})"/>')
                parts.append(f'<text x="{x0+j*cell+cell/2}" y="{y0+i*cell+cell/2-2}" text-anchor="middle" font-size="28" font-weight="700">{v}</text>')
                row_sum = sum(cm[i])
                parts.append(f'<text x="{x0+j*cell+cell/2}" y="{y0+i*cell+cell/2+24}" text-anchor="middle" class="label">{v/row_sum*100:.1f}%</text>')
    svg("v8_fig06_confusion_side_by_side.svg", "\n".join(parts), width, height)


def dataset_composition():
    labels = ["3B local 3000", "14B cloud 8677"]
    data = [
        [2174, 413, 413],
        [6278, 1200, 1199],
    ]
    cats = ["online_shopping", "ChnSentiCorp", "waimai_10k"]
    colors = ["#2563eb", "#16a34a", "#f59e0b"]
    width, height = 980, 520
    parts = [
        '<rect x="35" y="25" width="910" height="450" rx="18" class="card"/>',
        f'<text x="{width/2}" y="60" text-anchor="middle" class="title">Evaluation-set composition: local 3000 and cloud 8677</text>',
    ]
    x0, y0, w, h = 190, 145, 620, 62
    for i, row in enumerate(data):
        total = sum(row)
        x = x0
        parts.append(f'<text x="{x0-20}" y="{y0+i*120+38}" text-anchor="end" class="axis">{labels[i]}</text>')
        for c, v, col in zip(cats, row, colors):
            ww = w * v / total
            parts.append(f'<rect x="{x:.1f}" y="{y0+i*120}" width="{ww:.1f}" height="{h}" rx="6" fill="{col}"/>')
            if ww > 80:
                parts.append(f'<text x="{x+ww/2:.1f}" y="{y0+i*120+37}" text-anchor="middle" fill="#fff" font-size="15" font-weight="700">{v}</text>')
            x += ww
        parts.append(f'<text x="{x0+w+18}" y="{y0+i*120+38}" class="axis">n={total}</text>')
    for j, (c, col) in enumerate(zip(cats, colors)):
        lx = x0 + j * 190
        parts.append(f'<rect x="{lx}" y="390" width="14" height="14" fill="{col}"/>')
        parts.append(f'<text x="{lx+22}" y="402" class="legend">{c}</text>')
    svg("v8_fig07_dataset_composition.svg", "\n".join(parts), width, height)


def lora_efficiency():
    labels = ["3B QLoRA", "14B LoRA"]
    trainable = [0.9607, 0.4637]
    runtime = [8.75, 8.39]
    acc = [94.63, 96.20]
    width, height = 980, 560
    left, top, right, bottom = 120, 100, 910, 425
    parts = [
        '<rect x="35" y="25" width="910" height="490" rx="18" class="card"/>',
        f'<text x="{width/2}" y="60" text-anchor="middle" class="title">LoRA/QLoRA training efficiency summary</text>',
        f'<text x="{width/2}" y="82" text-anchor="middle" class="subtitle">Bubble size encodes final accuracy; x-axis is trainable parameter ratio; y-axis is training runtime.</text>',
    ]
    draw_axes(parts, left, top, right, bottom, 0, 10, 2)
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#334155"/>')
    for i, (lab, tp, rt, ac) in enumerate(zip(labels, trainable, runtime, acc)):
        x = left + (tp - 0.35) / (1.05 - 0.35) * (right - left)
        yy = y(rt, 0, 10, top, bottom)
        radius = 25 + (ac - 94) * 7
        col = "#2563eb" if i == 0 else "#f97316"
        parts.append(f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="{radius:.1f}" fill="{col}" opacity="0.82"/>')
        parts.append(f'<text x="{x:.1f}" y="{yy+4:.1f}" text-anchor="middle" fill="#fff" font-size="15" font-weight="700">{ac:.2f}%</text>')
        parts.append(f'<text x="{x:.1f}" y="{yy+radius+22:.1f}" text-anchor="middle" class="axis">{lab}</text>')
        parts.append(f'<text x="{x:.1f}" y="{yy-radius-10:.1f}" text-anchor="middle" class="label">{tp:.3f}% trainable</text>')
    for tick in [0.4, 0.6, 0.8, 1.0]:
        x = left + (tick - 0.35) / (1.05 - 0.35) * (right - left)
        parts.append(f'<text x="{x:.1f}" y="{bottom+28}" text-anchor="middle" class="axis">{tick:.1f}%</text>')
    parts.append('<text x="55" y="265" transform="rotate(-90 55 265)" text-anchor="middle" class="axis">Training runtime (hours)</text>')
    parts.append(f'<text x="{(left+right)/2}" y="{bottom+55}" text-anchor="middle" class="axis">Trainable parameter ratio</text>')
    svg("v8_fig08_lora_efficiency_bubble.svg", "\n".join(parts), width, height)


if __name__ == "__main__":
    bar_protocol()
    prompt_heatmap()
    step_bars(
        "v8_fig03_local3000_progress.svg",
        "Local 3B / 3000-sample validation chain",
        ["base\ndirect", "base\nbest prompt", "base\nreflection", "LoRA\ndirect", "LoRA\nbest prompt"],
        [91.47, 92.70, 93.10, 94.63, 94.67],
        90,
        95.5,
        ["#94a3b8", "url(#blueGrad)", "#60a5fa", "url(#orangeGrad)", "url(#greenGrad)"],
    )
    step_bars(
        "v8_fig04_cloud8677_progress.svg",
        "Cloud 14B / 8677-sample evaluation chain",
        ["direct\\nreparsed", "base\\np2 JSON", "base\\nreflection", "LoRA\\ndirect", "LoRA\\nbest prompt"],
        [90.05, 92.90, 91.90, 96.20, 96.13],
        88,
        98,
        ["#94a3b8", "url(#blueGrad)", "#60a5fa", "url(#orangeGrad)", "url(#greenGrad)"],
    )
    reflection_accounting()
    confusion_side_by_side()
    dataset_composition()
    lora_efficiency()
    print(f"v8 figures written to {FIG_DIR}")




