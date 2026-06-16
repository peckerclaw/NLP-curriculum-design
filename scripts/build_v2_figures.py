from pathlib import Path
import csv


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "sentiment-agent-qlora" / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PROMPT_LABELS = ["naive", "rules", "json", "few-shot", "hidden-CoT"]
ACC = {
    "3B base": [92.17, 91.63, 92.70, 89.50, 92.57],
    "3B LoRA": [94.53, 94.67, 94.60, 94.33, 94.67],
    "14B base": [90.62, 91.74, 92.90, 87.88, 92.28],
    "14B LoRA": [96.12, 95.63, 95.90, 95.94, 96.13],
}
MACRO = {
    "3B base": [92.10, 91.56, 92.66, 89.32, 92.53],
    "3B LoRA": [94.51, 94.65, 94.59, 94.32, 94.65],
    "14B base": [90.50, 91.67, 92.85, 87.62, 92.22],
    "14B LoRA": [96.10, 95.61, 95.89, 95.93, 96.12],
}
COLORS = ["#4E79A7", "#59A14F", "#F28E2B", "#E15759", "#BAB0AC", "#76B7B2"]


def write_svg(name, body, width=920, height=540):
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="#ffffff"/>
<style>
text {{ font-family: Arial, sans-serif; fill: #1f2933; }}
.title {{ font-size: 22px; font-weight: 700; }}
.axis {{ font-size: 13px; fill: #4b5563; }}
.label {{ font-size: 12px; fill: #374151; }}
.legend {{ font-size: 13px; }}
.grid {{ stroke: #d7dee8; stroke-width: 1; opacity: 0.8; }}
</style>
{body}
</svg>
"""
    (FIG_DIR / name).write_text(svg, encoding="utf-8")


def chart_area(width=920, height=540):
    return 80, 70, width - 70, height - 95


def y_map(v, y_min, y_max, top, bottom):
    return bottom - (v - y_min) / (y_max - y_min) * (bottom - top)


def x_map(i, n, left, right):
    return left + i / (n - 1) * (right - left) if n > 1 else (left + right) / 2


def line_chart(data, title, y_min, y_max, filename):
    width, height = 920, 540
    left, top, right, bottom = chart_area(width, height)
    parts = [f'<text x="{width/2}" y="36" text-anchor="middle" class="title">{title}</text>']
    for tick in range(int(y_min), int(y_max) + 1, 2):
        y = y_map(tick, y_min, y_max, top, bottom)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" class="axis">{tick}</text>')
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#374151"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#374151"/>')
    n = len(PROMPT_LABELS)
    for i, label in enumerate(PROMPT_LABELS):
        x = x_map(i, n, left, right)
        parts.append(f'<text x="{x:.1f}" y="{bottom+30}" text-anchor="middle" class="axis">{label}</text>')
    for si, (series, vals) in enumerate(data.items()):
        color = COLORS[si]
        pts = []
        for i, v in enumerate(vals):
            x = x_map(i, n, left, right)
            y = y_map(v, y_min, y_max, top, bottom)
            pts.append(f"{x:.1f},{y:.1f}")
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{" ".join(pts)}"/>')
        for i, v in enumerate(vals):
            x = x_map(i, n, left, right)
            y = y_map(v, y_min, y_max, top, bottom)
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>')
            parts.append(f'<text x="{x:.1f}" y="{y-9:.1f}" text-anchor="middle" class="label">{v:.2f}</text>')
        lx = left + (si % 2) * 180
        ly = height - 35 + (si // 2) * 18
        parts.append(f'<rect x="{lx}" y="{ly-10}" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="{lx+18}" y="{ly}" class="legend">{series}</text>')
    parts.append(f'<text x="28" y="{(top+bottom)/2}" transform="rotate(-90 28 {(top+bottom)/2})" text-anchor="middle" class="axis">Score (%)</text>')
    write_svg(filename, "\n".join(parts), width, height)


def bar_chart(labels, vals, title, ylabel, filename, y_min=0, y_max=100, colors=None, width=920, height=540):
    left, top, right, bottom = chart_area(width, height)
    colors = colors or [COLORS[i % len(COLORS)] for i in range(len(vals))]
    parts = [f'<text x="{width/2}" y="36" text-anchor="middle" class="title">{title}</text>']
    for tick in range(int(y_min), int(y_max) + 1, max(1, int((y_max - y_min) / 5))):
        y = y_map(tick, y_min, y_max, top, bottom)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" class="axis">{tick}</text>')
    n = len(labels)
    gap = 18
    bw = (right - left - gap * (n - 1)) / n
    for i, (label, val) in enumerate(zip(labels, vals)):
        x = left + i * (bw + gap)
        y = y_map(val, y_min, y_max, top, bottom)
        h = bottom - y
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="3" fill="{colors[i]}"/>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{y-8:.1f}" text-anchor="middle" class="label">{val:.2f}</text>')
        for li, piece in enumerate(label.split("\n")):
            parts.append(f'<text x="{x+bw/2:.1f}" y="{bottom+25+li*15}" text-anchor="middle" class="axis">{piece}</text>')
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#374151"/>')
    parts.append(f'<text x="28" y="{(top+bottom)/2}" transform="rotate(-90 28 {(top+bottom)/2})" text-anchor="middle" class="axis">{ylabel}</text>')
    write_svg(filename, "\n".join(parts), width, height)


def reflection_delta():
    labels = ["3B base", "3B LoRA", "14B base", "14B LoRA"]
    best_prompt = [92.70, 94.67, 92.90, 96.20]
    reflection = [93.10, 94.57, 91.90, 95.68]
    vals = [r - b for r, b in zip(reflection, best_prompt)]
    width, height = 860, 480
    left, top, right, bottom = chart_area(width, height)
    y_min, y_max = -1.3, 0.6
    parts = [f'<text x="{width/2}" y="36" text-anchor="middle" class="title">Reflection delta vs best non-reflection method</text>']
    zero = y_map(0, y_min, y_max, top, bottom)
    parts.append(f'<line x1="{left}" y1="{zero:.1f}" x2="{right}" y2="{zero:.1f}" stroke="#111827" stroke-width="1.3"/>')
    for tick in [-1.2, -0.8, -0.4, 0.0, 0.4]:
        y = y_map(tick, y_min, y_max, top, bottom)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" class="axis">{tick:+.1f}</text>')
    n, gap = len(labels), 40
    bw = (right - left - gap * (n - 1)) / n
    for i, (label, val) in enumerate(zip(labels, vals)):
        x = left + i * (bw + gap)
        y = y_map(val, y_min, y_max, top, bottom)
        color = "#59A14F" if val >= 0 else "#E15759"
        parts.append(f'<rect x="{x:.1f}" y="{min(y,zero):.1f}" width="{bw:.1f}" height="{abs(zero-y):.1f}" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{y-8 if val>=0 else y+18:.1f}" text-anchor="middle" class="label">{val:+.2f} pp</text>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{bottom+26}" text-anchor="middle" class="axis">{label}</text>')
    write_svg("v2_fig04_reflection_delta.svg", "\n".join(parts), width, height)


def grouped_efficiency():
    width, height = 860, 500
    left, top, right, bottom = chart_area(width, height)
    labels = ["3B QLoRA", "14B LoRA"]
    trainable = [0.9607, 0.4637]
    final_acc = [94.63, 96.20]
    gain = [3.16, 36.70]
    parts = [f'<text x="{width/2}" y="36" text-anchor="middle" class="title">LoRA efficiency: trainable ratio and final effect</text>']
    # Normalize three quantities to a 0-100 display scale; print actual values on bars.
    vals = [[v * 100 for v in trainable], final_acc, gain]
    names = ["trainable x100", "final acc", "direct gain"]
    colors = ["#4E79A7", "#F28E2B", "#59A14F"]
    y_min, y_max = 0, 100
    for tick in range(0, 101, 20):
        y = y_map(tick, y_min, y_max, top, bottom)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" class="axis">{tick}</text>')
    group_w = (right - left) / len(labels)
    bw = 48
    for gi, label in enumerate(labels):
        cx = left + group_w * gi + group_w / 2
        for si in range(3):
            x = cx - bw * 1.7 + si * bw * 1.25
            v = vals[si][gi]
            y = y_map(v, y_min, y_max, top, bottom)
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bottom-y:.1f}" rx="3" fill="{colors[si]}"/>')
            actual = f"{trainable[gi]:.3f}%" if si == 0 else f"{v:.2f}"
            parts.append(f'<text x="{x+bw/2:.1f}" y="{y-7:.1f}" text-anchor="middle" class="label">{actual}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{bottom+28}" text-anchor="middle" class="axis">{label}</text>')
    for si, name in enumerate(names):
        lx = left + si * 170
        ly = height - 34
        parts.append(f'<rect x="{lx}" y="{ly-11}" width="13" height="13" fill="{colors[si]}"/>')
        parts.append(f'<text x="{lx+20}" y="{ly}" class="legend">{name}</text>')
    write_svg("v2_fig05_lora_efficiency.svg", "\n".join(parts), width, height)


def confusion_matrix():
    pred_path = (
        ROOT / "cloud_finetune" / "full_runs" / "cloud-14b4bit-full-20260529-1935-final"
        / "sentiment-agent-qlora-cloud" / "results" / "cloud_runs"
        / "cloud-14b4bit-full-20260529-1935" / "finetuned_full_infer" / "predictions.csv"
    )
    cm = [[0, 0], [0, 0]]
    with pred_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            cm[int(row["label"])][int(row["pred"])] += 1
    width, height = 620, 520
    cell = 150
    x0, y0 = 180, 105
    max_v = max(max(r) for r in cm)
    parts = [f'<text x="{width/2}" y="36" text-anchor="middle" class="title">14B LoRA direct inference confusion matrix</text>']
    xlabels = ["pred negative", "pred positive"]
    ylabels = ["true negative", "true positive"]
    for j, label in enumerate(xlabels):
        parts.append(f'<text x="{x0+j*cell+cell/2}" y="{y0-18}" text-anchor="middle" class="axis">{label}</text>')
    for i, label in enumerate(ylabels):
        parts.append(f'<text x="{x0-18}" y="{y0+i*cell+cell/2+5}" text-anchor="end" class="axis">{label}</text>')
    for i in range(2):
        for j in range(2):
            v = cm[i][j]
            intensity = int(245 - 150 * (v / max_v))
            fill = f"rgb({intensity},{intensity+5},{255})"
            parts.append(f'<rect x="{x0+j*cell}" y="{y0+i*cell}" width="{cell}" height="{cell}" fill="{fill}" stroke="#ffffff" stroke-width="3"/>')
            parts.append(f'<text x="{x0+j*cell+cell/2}" y="{y0+i*cell+cell/2-2}" text-anchor="middle" font-size="24" font-weight="700">{v}</text>')
            pct = v / sum(cm[i]) * 100 if sum(cm[i]) else 0
            parts.append(f'<text x="{x0+j*cell+cell/2}" y="{y0+i*cell+cell/2+24}" text-anchor="middle" class="label">{pct:.1f}% of row</text>')
    write_svg("v2_fig06_14b_confusion_matrix.svg", "\n".join(parts), width, height)


if __name__ == "__main__":
    line_chart(ACC, "Prompt accuracy before and after LoRA", 86, 97, "v2_fig01_prompt_accuracy_line.svg")
    line_chart(MACRO, "Macro-F1 trend across prompt templates", 86, 97, "v2_fig02_prompt_macro_line.svg")
    bar_chart(
        ["direct\nbase", "best prompt\nbase", "reflection\nbase", "direct\nLoRA", "best prompt\nLoRA", "reflection\nLoRA"],
        [59.50, 92.90, 91.90, 96.20, 96.13, 95.68],
        "14B accuracy by intervention",
        "Accuracy (%)",
        "v2_fig03_14b_stage_gain_bar.svg",
        y_min=55,
        y_max=98,
        colors=["#8CD17D", "#4E79A7", "#A0CBE8", "#F28E2B", "#FFBE7D", "#BAB0AC"],
    )
    reflection_delta()
    grouped_efficiency()
    confusion_matrix()
    bar_chart(
        ["base infer", "LoRA train", "finetuned infer", "prompt+\nreflection"],
        [0.56, 8.39, 0.74, 9.10],
        "14B cloud runtime composition",
        "Elapsed time (hours)",
        "v2_fig07_runtime_breakdown.svg",
        y_min=0,
        y_max=10,
        colors=["#A0CBE8", "#F28E2B", "#FFBE7D", "#BAB0AC"],
        width=860,
        height=500,
    )
    print(f"figures written to {FIG_DIR}")

