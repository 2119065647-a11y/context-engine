"""Draw docs/images/answer_accuracy.png and answer_accuracy_tokens.png from answer_accuracy_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).parent
OUT = ROOT.parent / "docs" / "images"
LABELS = {
    "raw": "不用本项目\n(原始10段)",
    "ranked_medium": "本项目\nranked · medium",
    "edges_medium": "本项目\nedges · medium",
    "ranked_large": "本项目\nranked · large",
    "edges_large": "本项目\nedges · large",
}
COLORS = {"raw": "#9ca3af", "ranked_medium": "#60a5fa", "edges_medium": "#2563eb", "ranked_large": "#34d399", "edges_large": "#059669"}


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    summary = json.loads((ROOT / "answer_accuracy_results.json").read_text(encoding="utf-8"))["summary"]
    groups = list(LABELS)
    n = summary["questions"]
    OUT.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    acc = [summary["groups"][g]["accuracy"] * 100 for g in groups]
    lo = [acc[i] - summary["groups"][g]["ci95"][0] * 100 for i, g in enumerate(groups)]
    hi = [summary["groups"][g]["ci95"][1] * 100 - acc[i] for i, g in enumerate(groups)]
    bars = ax.bar([LABELS[g] for g in groups], acc, yerr=[lo, hi], capsize=5, color=[COLORS[g] for g in groups])
    for bar, value, up in zip(bars, acc, hi):
        ax.text(bar.get_x() + bar.get_width() / 2, value + up + 1.5, f"{value:.0f}%", ha="center", va="bottom", fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_ylabel("最终答案正确率 (%)")
    ax.set_title(f"最终答案准确率对比（C-MTEB T2Reranking，{n} 题，deepseek-chat 作答与评分）")
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.5, 0.01, "误差线为 95% Wilson 置信区间；评分由 LLM 完成，数值仅供相对比较", ha="center", fontsize=9, color="#6b7280")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "answer_accuracy.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    tokens = [summary["groups"][g]["context_tokens_median"] for g in groups]
    bars = ax.bar([LABELS[g] for g in groups], tokens, color=[COLORS[g] for g in groups])
    for bar, value in zip(bars, tokens):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 40, str(value), ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("喂给模型的上下文 token（中位数）")
    ax.set_title("各方案的上下文长度")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "answer_accuracy_tokens.png", dpi=160)
    plt.close(fig)
    print("saved:", OUT / "answer_accuracy.png", OUT / "answer_accuracy_tokens.png")


if __name__ == "__main__":
    main()
