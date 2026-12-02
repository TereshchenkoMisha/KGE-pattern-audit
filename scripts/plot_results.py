"""Render report figures from validated CSV tables (PNG at 300 dpi and SVG)."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def plot_tables(tables_dir: Path, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    tables_dir, output_dir = Path(tables_dir), Path(output_dir)
    manifest = json.loads((tables_dir / "manifest.json").read_text())
    for name, expected in manifest["table_sha256"].items():
        if hashlib.sha256((tables_dir / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Table changed since export: {name}; rerun table export")
    output_dir.mkdir(parents=True, exist_ok=True)
    models = ['transe', 'distmult', 'complex', 'rotate']
    labels = ['TransE*', 'DistMult', 'ComplEx', 'RotatE*']
    colors = {'baseline': '#9CA3AF', 'pattern': '#176B87'}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'savefig.facecolor': 'white'})
    main = pd.read_csv(tables_dir / 'fb15k237_main_results.csv').set_index('model').loc[models]
    n_relations = int(main.n_relations.iloc[0])
    assert main.n_relations.eq(n_relations).all()
    assert main.bootstrap_resamples.eq(10000).all()
    assert np.allclose(main.baseline_mae - main.pattern_mae, main.mae_improvement)
    footer = (f'FB15k-237; {n_relations} eligible relation types; targets average five test seeds. '
              '* Exploratory reruns (TransE, RotatE).')


    def export(figure, name):
        for extension in ['png', 'svg']:
            figure.savefig(output_dir / f'{name}.{extension}', dpi=300, bbox_inches='tight')
        plt.close(figure)


    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4), gridspec_kw={'width_ratios': [1.1, 1]})
    y = np.arange(4)
    axes[0].barh(y - .18, main.baseline_mae, height=.32, color=colors['baseline'], label='Frequency baseline')
    axes[0].barh(y + .18, main.pattern_mae, height=.32, color=colors['pattern'], label='Frequency + patterns')
    axes[0].set(yticks=y, yticklabels=labels, xlabel='Out-of-fold MAE (lower is better)', title='A. Prediction error')
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, .19)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='upper center', ncol=2, frameon=False, fontsize=10)
    for index, value in enumerate(main.baseline_mae):
        axes[0].text(value + .002, index - .18, f'{value:.4f}', va='center', fontsize=9)
    for index, value in enumerate(main.pattern_mae):
        axes[0].text(value + .002, index + .18, f'{value:.4f}', va='center', fontsize=9)
    delta = main.mae_improvement.to_numpy()
    low = main.mae_improvement_ci95_low.to_numpy()
    high = main.mae_improvement_ci95_high.to_numpy()
    axes[1].errorbar(delta, y, xerr=np.vstack([delta-low, high-delta]), fmt='o',
                     color=colors['pattern'], ecolor=colors['pattern'], capsize=4, markersize=6)
    axes[1].axvline(0, color='#444444', linewidth=1, linestyle='--')
    axes[1].set(yticks=y, yticklabels=labels, xlabel='MAE baseline − MAE pattern model',
                title='B. Paired improvement and 95% interval')
    axes[1].invert_yaxis()
    axes[1].set_xlim(-.0025, .0205)
    axes[1].set_xticks([0., .005, .010, .015, .020])
    axes[1].xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    axes[1].grid(axis='x', alpha=.18)
    fig.subplots_adjust(wspace=.35, bottom=.22, top=.80)
    fig.text(.01, .06, footer, fontsize=8.5)
    fig.text(.01, .015, 'Unweighted relation MAE; percentile bootstrap resamples relation rows (10,000 resamples, seed 0).', fontsize=8.5)
    export(fig, 'fb15k237_mae_and_improvement')

    predictions = pd.read_csv(tables_dir / 'fb15k237_oof_predictions.csv')
    limits_data = predictions[['true_mrr', 'baseline_prediction', 'pattern_prediction']].to_numpy()
    lower = min(0., float(limits_data.min()) - .03)
    upper = max(1., float(limits_data.max()) + .03)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5), sharex=True, sharey=True)
    for axis, model, label in zip(axes.flat, models, labels):
        rows = predictions[predictions.model.eq(model)]
        assert len(rows) == n_relations and rows.relation_id.is_unique
        axis.scatter(rows.true_mrr, rows.baseline_prediction, s=14, alpha=.5,
                     color=colors['baseline'], label='Frequency baseline')
        axis.scatter(rows.true_mrr, rows.pattern_prediction, s=14, alpha=.6,
                     color=colors['pattern'], label='Frequency + patterns')
        axis.plot([lower, upper], [lower, upper], color='#333333', linewidth=.8, linestyle='--')
        axis.set(title=label, xlim=(lower, upper), ylim=(lower, upper), aspect='equal')
        axis.grid(alpha=.12)
    fig.supxlabel('Observed per-relation mean test MRR (five seeds)', y=.07)
    fig.supylabel('Out-of-fold predicted MRR', x=.025)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='upper center', ncol=2, frameon=False)
    fig.subplots_adjust(top=.91, bottom=.14, left=.10, wspace=.16, hspace=.20)
    fig.text(.02, .015, footer + '\nFive shared relation-level outer folds; predictions are not clipped to [0, 1].', fontsize=8.5)
    export(fig, 'fb15k237_oof_predictions')

    ablations = pd.read_csv(tables_dir / 'fb15k237_ablations.csv')
    features = ['symmetry', 'inversion', 'composition', 'one_to_n']
    matrix = ablations.pivot(index='model', columns='removed_feature', values='mae_without_minus_full').loc[models, features]
    bound = max(float(np.abs(matrix.to_numpy()).max()), 1e-6)
    fig, axis = plt.subplots(figsize=(9.2, 4.8))
    heatmap = axis.imshow(matrix, cmap='RdBu_r', vmin=-bound, vmax=bound, aspect='auto')
    axis.set(xticks=range(4), xticklabels=['Symmetry', 'Inversion', 'Composition', '1-to-N'],
             yticks=range(4), yticklabels=labels, xlabel='Feature removed from the pattern model',
             title='Change in out-of-fold MAE after removing one feature')
    for row in range(4):
        for column in range(4):
            value = matrix.iloc[row, column]
            axis.text(column, row, f'{value:+.4f}', ha='center', va='center',
                      color='white' if abs(value) > bound*.65 else '#111111')
    fig.colorbar(heatmap, ax=axis, label='MAE without feature − MAE full pattern model')
    fig.subplots_adjust(bottom=.24)
    fig.text(.01, .06, footer, fontsize=8.5)
    fig.text(.01, .015, 'Positive: removal worsens MAE. Point differences; each reduced model retunes alpha inside the same outer folds.', fontsize=8.5)
    export(fig, 'fb15k237_ablations')

    manifest = {'matplotlib_version': matplotlib.__version__,
                'input_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in tables_dir.glob('*.csv')},
                'source_commit': json.loads((tables_dir / 'manifest.json').read_text())['source_commit'],
                'data_note': 'Analysis recomputed from canonical per-seed test outputs; archived means excluded.'}
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Exported three figures as PNG and SVG to', output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    plot_tables(args.tables_dir, args.output_dir)


if __name__ == "__main__":
    main()
