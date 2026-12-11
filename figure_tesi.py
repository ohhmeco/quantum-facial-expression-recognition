"""figure della tesi dai CSV prodotti dagli esperimenti (PNG + PDF)"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# palette categoriale validata (ordine fisso) e inchiostri
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, INK_2, GRID = "#1f1f1e", "#5f5e5a", "#e6e5e0"
LABEL_PREP = {"none": "encoding di Mengoni (pesi grezzi)", "center": "encoding centrato", "standardize": "encoding standardizzato"}
LABEL_PROT = {"SingleFace": "SingleFace", "WholeSet": "WholeSet", "Superposition": "Superposition (QRAM)"}


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 1.8,
        "lines.markersize": 6, "legend.frameon": False,
    })


def _legend_below(fig, ax, ncol: int = 2) -> None:
    """legenda sotto i grafici: non copre mai linee, punti o barre"""
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol, frameon=False)


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if not fig.legends:
        fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("scritta", out / f"{name}.png")


def _read(paths: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in paths if Path(p).is_file()]
    if not frames:
        raise SystemExit(f"Nessun CSV trovato tra: {paths}")
    return pd.concat(frames, ignore_index=True)


def _filter(d: pd.DataFrame, **kw) -> pd.DataFrame:
    for k, v in kw.items():
        if v is not None and k in d.columns:
            d = d[d[k].astype(str) == str(v)]
    return d


def _line(ax, x, y, lo, hi, i, label, dashed=False, band=True):
    c = SERIES[i % len(SERIES)]
    ax.plot(x, y, color=c, marker=MARKERS[i % len(MARKERS)], linestyle="--" if dashed else "-",
            label=label, markerfacecolor="white" if dashed else c, markeredgewidth=1.4)
    if band and lo is not None and not dashed:
        ax.fill_between(x, lo, hi, color=c, alpha=0.12, linewidth=0)


def _acc_axis(ax, xlabel):
    ax.set_ylim(0.0, 1.02)
    ax.axhline(0.5, color=INK_2, linewidth=0.8, linestyle=":")
    import matplotlib.transforms as mtransforms

    ax.text(1.005, 0.5, "caso", color=INK_2, fontsize=8, va="center", ha="left", clip_on=False,
            transform=mtransforms.blended_transform_factory(ax.transAxes, ax.transData))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("accuratezza")


# figure

def fig_encoding(args) -> None:
    d = _filter(_read(args.summary), region=args.region, topology=args.topology, selector=args.selector,
                encoder=args.encoder)
    if d.empty:
        raise SystemExit("Nessuna riga con questi filtri")
    protocols = [p for p in ("SingleFace", "WholeSet", "Superposition") if p in set(d.protocol)]
    fig, axes = plt.subplots(1, len(protocols), figsize=(4.6 * len(protocols), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, prot in zip(axes, protocols):
        x_all = []
        for i, prep in enumerate([p for p in ("none", "center", "standardize") if p in set(d.preprocess)]):
            g = d[(d.protocol == prot) & (d.preprocess == prep)].sort_values("nqubits")
            x = g.nqubits.astype(int).values
            x_all += list(x)
            _line(ax, x, g.qasm_accuracy_mean, g.qasm_accuracy_min, g.qasm_accuracy_max, i,
                  f"{LABEL_PREP.get(prep, prep)}, 1024 shot")
            _line(ax, x, g.ideal_quantum_accuracy_mean, None, None, i, f"{LABEL_PREP.get(prep, prep)}, infiniti shot", dashed=True)
        ax.set_xticks(sorted(set(x_all)))
        ax.set_title(LABEL_PROT.get(prot, prot))
        _acc_axis(ax, "qubit dati")
    fig.suptitle(args.title or f"{args.region or ''} {args.topology or ''} - selezione {args.selector or ''}".strip(), fontsize=11)
    _legend_below(fig, axes[0])
    _save(fig, Path(args.output_dir), args.name or f"encoding_{args.region}_{args.topology}")


def fig_mengoni(args) -> None:
    d = _filter(_read(args.summary), encoder=args.encoder)
    topologies = [t for t in ("complete", "meshed") if t in set(d.topology)]
    fig, axes = plt.subplots(1, len(topologies), figsize=(4.8 * len(topologies), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, topo in zip(axes, topologies):
        for i, prep in enumerate([p for p in ("none", "center") if p in set(d.preprocess)]):
            g = d[(d.topology == topo) & (d.preprocess == prep) & (d.protocol == args.protocol)].sort_values("n_vertices")
            x = g.n_vertices.astype(int).values
            _line(ax, x, g.qasm_accuracy_mean, g.qasm_accuracy_min, g.qasm_accuracy_max, i, f"{LABEL_PREP[prep]}, 1024 shot")
            _line(ax, x, g.ideal_quantum_accuracy_mean, None, None, i, f"{LABEL_PREP[prep]}, infiniti shot", dashed=True)
        g = d[(d.topology == topo) & (d.protocol == args.protocol)].groupby("n_vertices").raw_selected_accuracy_mean.mean()
        ax.plot(g.index, g.values, color=INK_2, linewidth=1.2, marker="x", label="classico (Frobenius)")
        ax.set_xticks(sorted(g.index))
        ax.set_title(f"grafo {'completo' if topo == 'complete' else 'meshed'} - {args.protocol}")
        _acc_axis(ax, "vertici della bocca (n)")
    _legend_below(fig, axes[0], ncol=3)
    _save(fig, Path(args.output_dir), args.name or f"mengoni_{args.protocol}")


def fig_bit(args) -> None:
    d = _filter(_read(args.summary), region=args.region, topology=args.topology, selector=args.selector,
                protocol=args.protocol)
    d = d[d.encoder.astype(str).str.startswith("qram-")].copy()
    d["bits"] = d.encoder.str.extract(r"b(\d+)$")[0].astype(float)
    ideal_x = (d.bits.max() if d.bits.notna().any() else 8) + 2
    d.loc[d.encoder == "qram-ideal", "bits"] = ideal_x
    preps = [p for p in ("none", "center") if p in set(d.preprocess)]
    fig, axes = plt.subplots(1, len(preps), figsize=(4.6 * len(preps), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    qs = [int(q) for q in (args.nqubits.split(",") if args.nqubits else sorted(set(d.nqubits))[:4])]
    for ax, prep in zip(axes, preps):
        for i, q in enumerate(qs):
            g = d[(d.preprocess == prep) & (d.nqubits.astype(int) == q)].sort_values("bits")
            _line(ax, g.bits, g.ideal_quantum_accuracy_mean, g.ideal_quantum_accuracy_min, g.ideal_quantum_accuracy_max, i, f"{q} qubit dati")
        ticks = sorted(set(d.bits.dropna()))
        ax.set_xticks(ticks)
        ax.set_xticklabels([("ideale" if t == ideal_x else str(int(t))) for t in ticks])
        ax.set_title(LABEL_PREP[prep])
        _acc_axis(ax, "bit per angolo nella QRAM")
    fig.suptitle(args.title or "Precisione della memoria QRAM (accuratezza a infiniti shot)", fontsize=11)
    _legend_below(fig, axes[0], ncol=4)
    _save(fig, Path(args.output_dir), args.name or f"bit_qram_{args.region}_{args.topology}")


def fig_risorse(args) -> None:
    d = _read(args.csv)
    d = d[d.kind.astype(str).str.startswith("compilato")]
    names = {"paper-shende": "Shende (senza QRAM)", "grover-rudolph": "Grover-Rudolph multiplexer (senza QRAM, = Shende)",
             "grover-rudolph-mcry": "GR multi-controllato", "qram-qrom": "QRAM QROM", "qram-bb": "QRAM bucket-brigade"}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for ax, col, lab in ((axes[0], "depth", "depth (gate u, cx)"), (axes[1], "qubits", "qubit")):
        for i, loader in enumerate([l for l in names if l in set(d.loader)]):
            g = d[d.loader == loader].sort_values("data_qubits").drop_duplicates("data_qubits", keep="last")
            _line(ax, g.data_qubits.astype(int), g[col].astype(float), None, None, i, names[loader],
                  dashed=(loader == "grover-rudolph"))
        ax.set_yscale("log")
        ax.set_xlabel("qubit dati")
        ax.set_ylabel(lab)
        ax.set_xticks(sorted(set(d.data_qubits.astype(int))))
    axes[0].set_title("Depth del circuito di coppia")
    axes[1].set_title("Qubit del circuito di coppia")
    _legend_below(fig, axes[0], ncol=3)
    _save(fig, Path(args.output_dir), args.name or "risorse_qram")


def fig_shots(args) -> None:
    d = _filter(_read(args.summary), region=args.region, topology=args.topology, protocol=args.protocol,
                nqubits=args.nqubits, encoder=args.encoder)
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for i, prep in enumerate([p for p in ("none", "center") if p in set(d.preprocess)]):
        g = d[d.preprocess == prep].groupby("shots").agg(m=("qasm_accuracy_mean", "mean"), lo=("qasm_accuracy_min", "min"),
                                                          hi=("qasm_accuracy_max", "max"), ideal=("ideal_quantum_accuracy_mean", "mean"))
        _line(ax, g.index.astype(float), g.m, g.lo, g.hi, i, f"{LABEL_PREP[prep]}")
        ax.axhline(g.ideal.mean(), color=SERIES[i], linestyle="--", linewidth=1.2,
                   label=f"{LABEL_PREP[prep]}, infiniti shot")
    ax.set_xscale("log")
    _acc_axis(ax, "shot per circuito")
    ax.set_title(args.title or f"{args.protocol}, {args.nqubits} qubit dati")
    _legend_below(fig, ax, ncol=2)
    _save(fig, Path(args.output_dir), args.name or "shots")


def fig_rumore(args) -> None:
    d = _read(args.csv)
    loaders = list(dict.fromkeys(d.loader))
    p2s = sorted(set(d.p2))
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    width = 0.8 / max(1, len(loaders))
    for i, loader in enumerate(loaders):
        g = d[d.loader == loader].set_index("p2").reindex(p2s)
        x = np.arange(len(p2s)) + i * width
        ax.bar(x, g.SingleFace_rumore, width=width - 0.04, color=SERIES[i], label=loader, edgecolor="white", linewidth=1.5)
        for xi, v in zip(x, g.SingleFace_rumore):
            if pd.notna(v):
                ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(np.arange(len(p2s)) + width * (len(loaders) - 1) / 2)
    ax.set_xticklabels([f"p2 = {p:g}" for p in p2s])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("accuratezza SingleFace")
    ax.set_title(args.title or "Rumore depolarizzante: senza QRAM vs QRAM")
    ax.grid(axis="x", visible=False)
    _legend_below(fig, ax, ncol=len(loaders))
    _save(fig, Path(args.output_dir), args.name or "rumore")


def fig_auto(args) -> None:
    root = Path(args.root)
    out = args.output_dir

    def ns(**kw):
        base = dict(output_dir=out, title=None, name=None, encoder=None, selector=None, region=None, topology=None,
                    protocol="WholeSet", nqubits=None)
        base.update(kw)
        return argparse.Namespace(**base)

    jobs = []
    for sel in ("fisher", "variance"):
        for region in ("face", "mouth", "half-mouth"):
            for topo in ("complete", "meshed"):
                jobs.append((fig_encoding, ns(summary=[str(root / f"grid_{sel}_{region}" / "summary.csv")], region=region,
                                              topology=topo, selector=sel, encoder="qram-ideal",
                                              name=f"encoding_{sel}_{region}_{topo}")))
    for region in ("face", "mouth", "half-mouth"):
        jobs.append((fig_encoding, ns(summary=[str(root / "grid_presence" / "summary.csv")], region=region, topology="meshed",
                                      selector="presence-variance", encoder="qram-ideal",
                                      name=f"encoding_presence-variance_{region}_meshed")))
    for prot in ("SingleFace", "WholeSet"):
        jobs.append((fig_mengoni, ns(summary=[str(root / "mengoni_qram" / "summary.csv")], encoder="qram-ideal", protocol=prot)))
    for region in ("mouth", "face"):
        jobs.append((fig_bit, ns(summary=[str(root / f"grid_variance_{region}" / "summary.csv")], region=region,
                                 topology="complete", selector="variance", protocol="SingleFace", nqubits="1,2,3,4",
                                 name=f"bit_qram_{region}_complete")))
    jobs.append((fig_risorse, ns(csv=[str(root / "risorse" / "qram_risorse.csv"),
                                      str(root / "risorse_gr_mcry" / "qram_risorse.csv")])))
    jobs.append((fig_shots, ns(summary=[str(p) for p in sorted(root.glob("shots_*/summary.csv"))] +
                                       [str(root / "grid_variance_mouth" / "summary.csv")],
                               region="mouth", topology="complete", protocol="SingleFace", nqubits="3", encoder="qram-ideal")))
    jobs.append((fig_rumore, ns(csv=[str(p) for p in sorted((root / "rumore").glob("*.csv"))])))
    jobs.append((fig_rumore, ns(csv=[str(p) for p in sorted((root / "rumore_bb").glob("*.csv"))], name="rumore_bucket_brigade",
                                title="Rumore depolarizzante con bucket-brigade (sottoinsieme)")))
    for fn, a in jobs:
        try:
            fn(a)
        except (SystemExit, KeyError, ValueError) as exc:
            print(f"saltata {fn.__name__} ({getattr(a, 'name', '') or ''}): {exc}")


def main() -> int:
    _style()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, summary=True):
        if summary:
            sp.add_argument("--summary", nargs="+", required=True)
        sp.add_argument("--output-dir", default="figure")
        sp.add_argument("--title", default=None)
        sp.add_argument("--name", default=None)
        sp.add_argument("--encoder", default=None)

    sp = sub.add_parser("encoding"); common(sp)
    sp.add_argument("--region"); sp.add_argument("--topology"); sp.add_argument("--selector")
    sp.set_defaults(fn=fig_encoding)
    sp = sub.add_parser("mengoni"); common(sp)
    sp.add_argument("--protocol", default="SingleFace", choices=("SingleFace", "WholeSet"))
    sp.set_defaults(fn=fig_mengoni)
    sp = sub.add_parser("bit"); common(sp)
    sp.add_argument("--region"); sp.add_argument("--topology"); sp.add_argument("--selector")
    sp.add_argument("--protocol", default="SingleFace"); sp.add_argument("--nqubits", default=None, help="es. 1,2,3")
    sp.set_defaults(fn=fig_bit)
    sp = sub.add_parser("risorse"); common(sp, summary=False)
    sp.add_argument("--csv", nargs="+", required=True)
    sp.set_defaults(fn=fig_risorse)
    sp = sub.add_parser("shots"); common(sp)
    sp.add_argument("--region"); sp.add_argument("--topology")
    sp.add_argument("--protocol", default="SingleFace"); sp.add_argument("--nqubits", default="3")
    sp.set_defaults(fn=fig_shots)
    sp = sub.add_parser("rumore"); common(sp, summary=False)
    sp.add_argument("--csv", nargs="+", required=True)
    sp.set_defaults(fn=fig_rumore)
    sp = sub.add_parser("auto")
    sp.add_argument("--root", default="risultati_cluster")
    sp.add_argument("--output-dir", default="figure")
    sp.set_defaults(fn=fig_auto)
    args = p.parse_args()
    args.fn(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
