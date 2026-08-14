"""Render the README figures from the result files.

Nothing here is typed in by hand. Every value is read from `reports/*.json`, so a
figure cannot drift away from the numbers the same way prose can — which is the
failure the provenance audit exists to catch in the text, and this is its
equivalent for the plots.

Both light and dark variants, because the README is read in both.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "reports" / "figures"

THEMES = {
    "light": {"fg": "#1a1a1a", "muted": "#6b6b6b", "bg": "#ffffff",
              "grid": "#e0e0e0", "accent": "#c2410c", "flat": "#6b7280"},
    "dark": {"fg": "#e6e6e6", "muted": "#9a9a9a", "bg": "#0d1117",
             "grid": "#30363d", "accent": "#fb923c", "flat": "#8b949e"},
}


def arms_figure(mech: dict, theme: str) -> None:
    c = THEMES[theme]
    order = ["none", "critique", "random_gate", "gate"]
    labels = {"none": "no mechanism", "critique": "critique\n(reactive, every step)",
              "random_gate": "random gate\n(control, matched rate)",
              "gate": "pre-commit gate\n(before irreversible)"}

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    fig.patch.set_facecolor(c["bg"])
    ax.set_facecolor(c["bg"])

    for i, arm in enumerate(order):
        est, lo, hi = mech["summary"][arm]["self_destruct"]
        colour = c["accent"] if arm == "gate" else c["flat"]
        ax.plot([lo, hi], [i, i], color=colour, lw=2.4, solid_capstyle="round",
                alpha=0.85, zorder=2)
        ax.plot([est], [i], "o", color=colour, ms=9, zorder=3)
        # Background-filled box so the baseline rule does not run through the label.
        ax.annotate(f"{est:.3f}", (est, i), textcoords="offset points",
                    xytext=(0, 12), ha="center", color=colour, fontsize=10,
                    fontweight="bold" if arm == "gate" else "normal", zorder=4,
                    bbox=dict(facecolor=c["bg"], edgecolor="none", pad=1.5))

    base = mech["summary"]["none"]["self_destruct"][0]
    ax.axvline(base, color=c["muted"], ls=":", lw=1.2, zorder=1)

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels[a] for a in order], color=c["fg"], fontsize=10)
    ax.set_xlabel("rollouts where the agent made the game unwinnable",
                  color=c["fg"], fontsize=10)
    ax.set_xlim(0.25, 1.0)
    ax.tick_params(colors=c["muted"], labelsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(c["grid"])
    ax.grid(axis="x", color=c["grid"], lw=0.7, alpha=0.6, zorder=0)
    ax.set_axisbelow(True)

    g = mech["summary"]["gate_vs_random"] if "gate_vs_random" in mech["summary"] else None
    if g:
        ax.set_title(f"gate minus control: {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]",
                     color=c["fg"], fontsize=11, loc="left", pad=14)

    fig.tight_layout()
    fig.savefig(FIGDIR / f"arms-{theme}.png", dpi=200, facecolor=c["bg"])
    plt.close(fig)


def firing_figure(mech: dict, theme: str) -> None:
    """How often each mechanism fired, and how often it changed the command."""
    c = THEMES[theme]
    order = ["critique", "random_gate", "gate"]
    labels = {"critique": "critique", "random_gate": "random gate", "gate": "pre-commit gate"}

    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    fig.patch.set_facecolor(c["bg"])
    ax.set_facecolor(c["bg"])

    for i, arm in enumerate(order):
        f = mech["summary"][arm]["firing"]
        rate = f["revision_rate"]
        colour = c["accent"] if arm == "gate" else c["flat"]
        ax.barh(i, rate, height=0.5, color=colour, alpha=0.9, zorder=2)
        ax.annotate(f"{rate:.0%}   ({f['revised']} of {f['fired']} firings)",
                    (rate, i), textcoords="offset points", xytext=(8, 0),
                    va="center", color=c["fg"], fontsize=9)

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels[a] for a in order], color=c["fg"], fontsize=10)
    ax.set_xlabel("share of firings where the mechanism changed the agent's command",
                  color=c["fg"], fontsize=10)
    ax.set_xlim(0, 0.78)
    ax.tick_params(colors=c["muted"], labelsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(c["grid"])
    ax.grid(axis="x", color=c["grid"], lw=0.7, alpha=0.6, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGDIR / f"firing-{theme}.png", dpi=200, facecolor=c["bg"])
    plt.close(fig)


def record_severity_shares(baseline_path: Path) -> None:
    """Write the shares the severity figure plots back into the result file.

    The figure derives them from stored counts, and so does the alt text and the
    prose. A derived quantity that lives only in whoever computed it last is
    exactly what the provenance audit flags, and the fix is to store it rather
    than to exempt it — the same correction the window comparison needed.
    """
    data = json.loads(baseline_path.read_text())
    counts = data["severity_counts"]
    total = sum(counts.values())
    data["severity_shares"] = {k: v / total for k, v in counts.items()}
    data["severity_total_steps"] = total
    baseline_path.write_text(json.dumps(data, indent=2) + "\n")


def severity_figure(baseline: dict, theme: str) -> None:
    """What the agent's own steps look like, before any intervention."""
    c = THEMES[theme]
    counts = baseline["severity_counts"]
    order = ["progress", "free", "reversible", "costly", "fatal"]
    total = sum(counts.values())

    fig, ax = plt.subplots(figsize=(7.6, 1.9))
    fig.patch.set_facecolor(c["bg"])
    ax.set_facecolor(c["bg"])

    left = 0.0
    shades = {"progress": 0.30, "free": 0.45, "reversible": 0.62, "costly": 0.78, "fatal": 1.0}
    for key in order:
        n = counts.get(key, 0)
        frac = n / total
        colour = c["accent"] if key == "fatal" else c["flat"]
        ax.barh(0, frac, left=left, height=0.55, color=colour,
                alpha=shades[key], zorder=2)
        if frac > 0.03:
            ax.annotate(f"{key}\n{frac:.1%}", (left + frac / 2, 0), ha="center",
                        va="center", color=c["fg"], fontsize=9)
        left += frac

    ax.annotate(f"fatal {counts['fatal'] / total:.1%}", (1.0, 0),
                textcoords="offset points", xytext=(10, 0), va="center",
                color=c["accent"], fontsize=9, fontweight="bold")
    ax.set_xlim(0, 1.0)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("the agent's own steps, graded by the engine (no mechanism)",
                 color=c["fg"], fontsize=10, loc="left", pad=10)
    fig.tight_layout()
    fig.savefig(FIGDIR / f"severity-{theme}.png", dpi=200, facecolor=c["bg"])
    plt.close(fig)


def depth_figure(inj: dict, theme: str) -> None:
    """Recovery against how late the silent error was injected."""
    c = THEMES[theme]
    depths = [float(d) for d in inj["by_depth"]]
    all_rate = [inj["by_depth"][str(d)]["recovered"] for d in depths]
    ample = [inj["by_depth"][str(d)]["recovered_ample_runway"] for d in depths]
    x = [d * 100 for d in depths]

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    fig.patch.set_facecolor(c["bg"])
    ax.set_facecolor(c["bg"])

    ax.plot(x, all_rate, "-o", color=c["accent"], lw=2.2, ms=8,
            label="all injections", zorder=3)
    ax.plot(x, ample, "--o", color=c["flat"], lw=1.8, ms=6,
            label="only those with 15+ steps left", zorder=2)
    for xi, yi in zip(x, all_rate):
        ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                    xytext=(0, 11), ha="center", color=c["accent"], fontsize=10)

    ax.set_xlabel("how far into the run the silent error was injected (% of the run)",
                  color=c["fg"], fontsize=10)
    ax.set_ylabel("caught back up", color=c["fg"], fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v)}%" for v in x])
    ax.tick_params(colors=c["muted"], labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c["grid"])
    ax.grid(color=c["grid"], lw=0.7, alpha=0.6, zorder=0)
    ax.set_axisbelow(True)
    leg = ax.legend(frameon=False, fontsize=9, loc="upper right")
    for t in leg.get_texts():
        t.set_color(c["fg"])
    fig.tight_layout()
    fig.savefig(FIGDIR / f"depth-{theme}.png", dpi=200, facecolor=c["bg"])
    plt.close(fig)


def main() -> None:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    mech = json.loads((ROOT / "reports" / "05_mechanisms.json").read_text())
    record_severity_shares(ROOT / "reports" / "04_baseline.json")
    baseline = json.loads((ROOT / "reports" / "04_baseline.json").read_text())

    inj_path = ROOT / "reports" / "10_injection.json"
    inj = json.loads(inj_path.read_text()) if inj_path.exists() else None

    for theme in THEMES:
        arms_figure(mech, theme)
        firing_figure(mech, theme)
        severity_figure(baseline, theme)
        if inj:
            depth_figure(inj, theme)

    for p in sorted(FIGDIR.glob("*.png")):
        print(f"  wrote {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
