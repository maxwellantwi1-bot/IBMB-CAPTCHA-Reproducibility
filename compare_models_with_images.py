"""Evaluate saved CAPTCHA models only on their recorded 20% test partitions.

Place this file in the project root and run:
    python compare_models_with_images.py
    python compare_models_with_images.py --versions 1 2
    python compare_models_with_images.py --versions 2

Requires each selected model's heldout_results/model_vN/ directory, generated
by save_heldout_report() in the supplied model_trainer.py. Required files:
    test_metrics.json, train_partition.csv, test_partition.csv,
    test_predictions.csv
The script checks the model checksum, partition sizes, disjoint row indices,
source ground-truth labels and regenerated predictions. It never refits models,
creates a new random split, or evaluates training rows. Missing or inconsistent
records cause a clear error instead of silently using the full dataset.

Figures are saved in thesis_figures/heldout_comparison_<versions>_<timestamp>/.
All evaluated metrics, ROC plots and score-distribution plots use test-only
predictions. Feature importance describes the saved training-fitted model.
Separate historical holdouts are described as separate cohorts; their metrics
are not a controlled same-test comparison. Identical feature combinations may
still cross the original row split; overlap is counted and reported.
"""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import math
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                            f1_score, roc_auc_score, roc_curve, confusion_matrix)

def _make_figures(entries, feature_names, directory, threshold):
    """Generate the seven original figure types without calling the old script."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    generated = []
    colors = ['#2E86AB', '#A23B72']
    keys = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc', 'FAR', 'FRR']
    names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC', 'FAR', 'FRR']

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(directory / filename, dpi=300, bbox_inches='tight')
        plt.close(fig)
        generated.append(filename)

    with plt.style.context('seaborn-v0_8-darkgrid'):
        for entry in entries:
            cm = np.asarray(entry['metrics']['confusion_matrix'])
            fig, ax = plt.subplots(figsize=(8, 6))
            image = ax.imshow(cm, cmap='Blues', vmin=0)
            fig.colorbar(image, ax=ax)
            ax.grid(False)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=16,
                            color='white' if cm[i, j] > cm.max()/2 else 'black')
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Bot', 'Human'],
                   yticklabels=['Bot', 'Human'], xlabel='Predicted Label', ylabel='Actual Label',
                   title=f"Confusion Matrix - {entry['label']}\nHeld-out n={cm.sum()}, model.predict rule")
            save(fig, f"confusion_matrix_v{entry['version']}.png")

        fig, ax = plt.subplots(figsize=(8, 6))
        for i, entry in enumerate(entries):
            fpr, tpr, _ = roc_curve(entry['truth'], entry['probabilities'])
            ax.plot(fpr, tpr, lw=2, color=colors[i % len(colors)],
                    label=f"{entry['label']} (AUC={entry['metrics']['auc_roc']:.4f})")
        ax.plot([0, 1], [0, 1], '--', color='gray', label='Random classifier')
        ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel='False Positive Rate',
               ylabel='True Positive Rate', title='ROC Curves - Held-out Model Comparison')
        ax.legend(loc='lower right')
        save(fig, 'roc_curves_comparison.png')

        current = entries[-1]
        importance = current['model'].feature_importances_
        order = np.argsort(importance)[::-1]
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(np.arange(len(order)), importance[order],
                      color=plt.cm.Blues(np.linspace(.4, .9, len(order))))
        ax.set_xticks(np.arange(len(order)), [feature_names[i] for i in order], rotation=35, ha='right')
        ax.set(ylabel='Impurity Importance', xlabel='Features',
               title=f"Feature Importance - {current['label']} (training-fitted model)")
        ax.set_ylim(0, max(importance)*1.18)
        ax.bar_label(bars, labels=[f'{v:.3f}' for v in importance[order]], padding=4)
        save(fig, f"feature_importance_v{current['version']}.png")

        p = current['probabilities']; truth = current['truth']
        human = p[truth == 1]; bot = p[truth == 0]
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for values, label, color in [(human, 'Human', colors[0]), (bot, 'Bot', colors[1])]:
            axes[0].hist(values, bins=np.linspace(0, 1, 31), alpha=.65, label=label,
                         color=color, edgecolor='black', linewidth=.4)
        axes[0].axvline(threshold, color='orange', linestyle='--', label=f'Reference line ({threshold:g})')
        axes[0].axvline(.4, color='tomato', linestyle=':', label='Application bot threshold (0.40)')
        axes[0].set(xlabel='RF Human Probability', ylabel='Held-out Frequency', title='Score Distribution by Class')
        axes[0].legend(fontsize=9)
        boxes = axes[1].boxplot([human, bot], patch_artist=True)
        for patch, color in zip(boxes['boxes'], colors): patch.set_facecolor(color)
        axes[1].set_xticks([1, 2], ['Human', 'Bot'])
        axes[1].axhline(threshold, color='orange', linestyle='--', label=f'Reference line ({threshold:g})')
        axes[1].axhline(.4, color='tomato', linestyle=':')
        axes[1].set(ylabel='RF Human Probability', ylim=(-.03, 1.08), title='Score Distribution Box Plot')
        axes[1].text(.02, .98, f'Human: mean={human.mean():.3f}, SD={human.std():.3f}\n'
                     f'Bot: mean={bot.mean():.3f}, SD={bot.std():.3f}',
                     transform=axes[1].transAxes, va='top', fontsize=9)
        axes[1].legend(loc='lower right', fontsize=9)
        fig.suptitle(f"Score Distribution Analysis - {current['label']} (held-out)")
        save(fig, f"score_distribution_v{current['version']}.png")

        fig, ax = plt.subplots(figsize=(11, 6))
        x = np.arange(4); width = .7 / len(entries)
        for i, entry in enumerate(entries):
            values = [entry['metrics'][k] for k in keys[:4]]
            bars = ax.bar(x - .35 + width/2 + i*width, values, width,
                          label=entry['label'], color=colors[i % len(colors)], edgecolor='black', linewidth=.5)
            ax.bar_label(bars, labels=[f'{v:.2%}' for v in values], padding=4, fontsize=9)
        ax.set_xticks(x, names[:4]);ax.set(ylim=(0, 1.15), ylabel='Score', title='Held-out Model Performance Comparison')
        ax.legend(loc='lower right', fontsize=9)
        save(fig, 'performance_comparison.png')

        rows = []
        for key, name in zip(keys, names):
            row = [name] + [f"{e['metrics'][key]:.2%}" for e in entries]
            if len(entries) == 2:
                delta = 100*(entries[1]['metrics'][key] - entries[0]['metrics'][key])
                row.append(f'{delta:+.2f} pp')
            rows.append(row)
        headers = ['Metric'] + [e['label'].replace(' ', '\n', 1) for e in entries]
        if len(entries) == 2: headers.append('Current minus reference\n(percentage points)')
        fig, ax = plt.subplots(figsize=(13 if len(entries) == 2 else 8, 5))
        ax.axis('off')
        table = ax.table(cellText=rows, colLabels=headers, cellLoc='center', loc='center',
                         colWidths=[1/len(headers)]*len(headers))
        table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1, 2.3)
        for (i, j), cell in table.get_celld().items():
            cell.set_edgecolor('#D9D9D9')
            if i == 0:cell.set_facecolor('#40466E');cell.set_text_props(color='white', weight='bold')
            elif len(entries)==2 and j==len(headers)-1:
                delta=entries[1]['metrics'][keys[i-1]]-entries[0]['metrics'][keys[i-1]]
                good=delta < 0 if keys[i-1] in ['FAR','FRR'] else delta > 0
                cell.set_facecolor('#FFFFCC' if abs(delta)<1e-12 else '#DDF0DC' if good else '#F6DCDC')
        ax.set_title('Held-out Classification Performance Summary', fontweight='bold', pad=16)
        save(fig, 'classification_report_table.png')
    return generated


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_verified_holdout(version, models_dir, heldout_dir):
    """Load the saved estimator and its recorded test set; never fit or split."""
    model_path = Path(models_dir) / f'random_forest_model_v{version}.pkl'
    folder = Path(heldout_dir) / f'model_v{version}'
    needed = [model_path] + [folder / f for f in (
        'test_metrics.json', 'train_partition.csv', 'test_partition.csv', 'test_predictions.csv')]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise ValueError(
            f'Model v{version}: missing held-out evidence:\n  ' + '\n  '.join(missing) +
            '\nUse the model-specific heldout_results generated during training. '
            'For an older model without saved partitions, rerun the supplied trainer '
            'to create a NEW version and its test records; do not relabel a new split as its historical holdout.')
    record = json.loads((folder / 'test_metrics.json').read_text(encoding='utf-8'))
    if record.get('version') != version:
        raise ValueError(f'Model v{version}: report version mismatch.')
    if record.get('label_source') != 'ground_truth':
        raise ValueError(f'Model v{version}: evaluation requires source ground_truth, not decision/proxy labels.')
    if record.get('model_sha256') != file_hash(model_path):
        raise ValueError(f'Model v{version}: model checksum differs from its held-out report.')
    split = record.get('split', {})
    if split.get('test_size') != .2 or split.get('stratify') != 'y':
        raise ValueError(f'Model v{version}: this is not the recorded stratified 20% evaluation.')
    # Model files are supplied by the project owner; only load trusted joblib files.
    model = joblib.load(model_path)
    if set(model.classes_) != {0, 1}:
        raise ValueError(f'Model v{version}: expected numeric labels Bot=0 and Human=1.')
    if hasattr(model, 'feature_names_in_'):
        features = list(model.feature_names_in_)
    else:
        feature_path = Path(models_dir) / f'feature_columns_v{version}.txt'
        if not feature_path.is_file():
            raise ValueError(f'Model v{version}: feature-column file is required.')
        features = feature_path.read_text(encoding='utf-8').splitlines()
        features = [f.strip() for f in features if f.strip()]
    if len(features) != model.n_features_in_ or len(set(features)) != len(features):
        raise ValueError(f'Model v{version}: inconsistent feature definitions.')
    partitions = {}
    for name in ['train', 'test']:
        df = pd.read_csv(folder / f'{name}_partition.csv')
        required = ['source_row_index', 'ground_truth'] + features
        if not set(required).issubset(df.columns):
            raise ValueError(f'Model v{version}: {name} partition is missing required features or labels.')
        ids = pd.to_numeric(df.source_row_index, errors='raise')
        if ids.isna().any() or (ids < 0).any() or (ids % 1 != 0).any() or ids.duplicated().any():
            raise ValueError(f'Model v{version}: invalid or duplicate source row indices.')
        df['source_row_index'] = ids.astype(int)
        y = df.ground_truth.map({'Bot': 0, 'Human': 1})
        if y.isna().any() or y.nunique() != 2:
            raise ValueError(f'Model v{version}: {name} must contain valid labels and both classes.')
        df[features] = df[features].apply(pd.to_numeric, errors='raise')
        if not np.isfinite(df[features].to_numpy()).all():
            raise ValueError(f'Model v{version}: invalid feature values.')
        partitions[name] = df
    train, test = partitions['train'], partitions['test']
    n = int(record['total_dataset_records'])
    train_ids, test_ids = set(train.source_row_index), set(test.source_row_index)
    if train_ids & test_ids or train_ids | test_ids != set(range(n)):
        raise ValueError(f'Model v{version}: training/test rows overlap or do not cover the recorded dataset.')
    if len(test) != math.ceil(.2*n) or len(train) != n-len(test):
        raise ValueError(f'Model v{version}: partition sizes do not match a 20% holdout.')
    if len(test) != record.get('test_records') or len(train) != record.get('training_records'):
        raise ValueError(f'Model v{version}: partition sizes differ from the saved report.')
    y = test.ground_truth.map({'Bot': 0, 'Human': 1}).to_numpy()
    X_test = test[features]
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    cached = pd.read_csv(folder / 'test_predictions.csv')
    if not {'source_row_index', 'actual', 'predicted', 'human_probability'}.issubset(cached.columns):
        raise ValueError(f'Model v{version}: saved predictions have missing columns.')
    if cached.source_row_index.duplicated().any() or set(cached.source_row_index) != test_ids:
        raise ValueError(f'Model v{version}: cached predictions do not match the test rows.')
    cached = cached.set_index('source_row_index').loc[test.source_row_index]
    if (not np.array_equal(cached.actual.to_numpy(), y)
        or not np.array_equal(cached.predicted.to_numpy(), pred)
        or not np.allclose(cached.human_probability.to_numpy(), prob, rtol=1e-10, atol=1e-12)):
        raise ValueError(f'Model v{version}: fresh predictions differ from the saved training-run predictions.')
    matrix = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = map(int, matrix.ravel())
    metrics = dict(accuracy=float(accuracy_score(y, pred)),
                   precision=float(precision_score(y, pred, zero_division=0)),
                   recall=float(recall_score(y, pred, zero_division=0)),
                   f1_score=float(f1_score(y, pred, zero_division=0)),
                   auc_roc=float(roc_auc_score(y, prob)), FAR=fp/(tn+fp), FRR=fn/(fn+tp),
                   confusion_matrix=matrix.tolist(), n_test=len(test))
    for key in ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc', 'FAR', 'FRR']:
        if record.get(key) is None or not np.isclose(metrics[key], record[key], rtol=1e-10, atol=1e-12):
            raise ValueError(f'Model v{version}: {key} differs from the saved report.')
    if metrics['confusion_matrix'] != record.get('confusion_matrix'):
        raise ValueError(f'Model v{version}: confusion matrix differs from the saved report.')
    overlap = len(set(map(tuple, train[features].to_numpy())) & set(map(tuple, test[features].to_numpy())))
    if overlap:
        warnings.warn(f'Model v{version}: {overlap} identical feature combinations cross the original row split. '
                      'Rows are held out, but duplicate-feature independence is not established.')
    if not record.get('dataset_sha256'):
        raise ValueError(f'Model v{version}: saved dataset checksum is missing.')
    return dict(version=version, label=f'Model v{version} (n={len(test)})',
                model=model, features=features, truth=y, predictions=pred, probabilities=prob,
                metrics=metrics, source_indices=test.source_row_index.to_numpy(),
                dataset_sha256=record['dataset_sha256'], model_sha256=record['model_sha256'],
                exact_feature_overlap_groups=overlap, train_n=len(train), test_frame=test)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Generate figures from recorded 20% held-out test partitions only.')
    parser.add_argument('--versions', type=int, nargs='+', help='One or two saved model versions; default: latest two')
    parser.add_argument('--models-dir', default='models')
    parser.add_argument('--heldout-dir', default='heldout_results')
    parser.add_argument('--output-dir', help='New destination directory; default: a unique directory under thesis_figures')
    args = parser.parse_args(argv)
    available = []
    for p in Path(args.models_dir).glob('random_forest_model_v*.pkl'):
        try: available.append(int(p.stem.rsplit('_v', 1)[1]))
        except ValueError: pass
    versions = args.versions or sorted(available)[-2:]
    if not 1 <= len(versions) <= 2 or len(set(versions)) != len(versions):
        raise ValueError('Select one or two distinct model versions. No trained models may have been found.')
    # Verify every model before creating any output. Do not silently skip failures.
    entries = [load_verified_holdout(v, args.models_dir, args.heldout_dir) for v in versions]
    same_test = (len(entries) == 2 and entries[0]['dataset_sha256'] == entries[1]['dataset_sha256']
                 and set(entries[0]['source_indices']) == set(entries[1]['source_indices']))
    if same_test:
        # Check actual feature/label values, not only row indices and a claimed hash.
        a, b = entries
        shared = sorted(set(a['features']) & set(b['features']))
        left = a['test_frame'].set_index('source_row_index').sort_index()
        right = b['test_frame'].set_index('source_row_index').sort_index()
        if not np.array_equal(left.ground_truth.to_numpy(), right.ground_truth.to_numpy()):
            raise ValueError('The models claim the same test rows but their labels differ.')
        if shared and not np.allclose(left[shared], right[shared], rtol=1e-12, atol=1e-12):
            raise ValueError('The models claim the same test rows but their shared feature values differ.')
    scope = ('Both saved models use the same recorded test rows.' if same_test else
             'Each saved model uses its own recorded 20% test set; cross-model differences are descriptive, not a controlled same-test experiment.'
             if len(entries) == 2 else 'One saved model evaluated on its recorded 20% test set.')
    print(scope)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = Path(args.output_dir or f'thesis_figures/heldout_comparison_{"_".join(map(str, versions))}_{stamp}')
    output.mkdir(parents=True, exist_ok=False)
    # 0.55 and 0.40 are reference lines in score plots only. Class decisions
    # come from the saved classifier's model.predict(), as in the trainer.
    generated = _make_figures(entries, entries[-1]['features'], output, .55)
    metrics_output = {'comparison_scope': scope, 'prediction_rule': 'saved model.predict; Human=1; Bot=0',
                      'evaluation_scope': 'recorded_20_percent_holdout', 'models': {}}
    report = ['IBMB CAPTCHA - RECORDED 20% HELD-OUT EVALUATION', scope,
              'Models are unchanged; no estimator was fitted or retrained.',
              'All prediction metrics and score distributions use test rows only.',
              'Feature importance describes the saved training-fitted model.',
              'Decisions use model.predict, not the two-stage application policy.',
              'The 0.55 and 0.40 plot lines are application references only.',
              'Signed differences are percentage points; they are not significance tests.', '']
    for entry in entries:
        v = entry['version']
        details = dict(entry['metrics'], train_n=entry['train_n'],
                       dataset_sha256=entry['dataset_sha256'], model_sha256=entry['model_sha256'],
                       exact_feature_overlap_groups=entry['exact_feature_overlap_groups'])
        metrics_output['models'][str(v)] = details
        table = pd.DataFrame({'source_row_index': entry['source_indices'], 'actual': entry['truth'],
                              'predicted': entry['predictions'], 'human_probability': entry['probabilities']})
        table.to_csv(output / f'test_predictions_v{v}.csv', index=False)
        report += [f'Model v{v}: train n={entry["train_n"]}; test n={entry["metrics"]["n_test"]}',
                   f'Confusion matrix [Bot, Human]: {entry["metrics"]["confusion_matrix"]}',
                   f'Identical feature combinations crossing original split: {entry["exact_feature_overlap_groups"]}']
        report += [f'{k}: {entry["metrics"][k]:.6%}' for k in
                   ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc', 'FAR', 'FRR']]
        print(f'Model v{v}: {entry["metrics"]["n_test"]} test rows; '
              f'accuracy={entry["metrics"]["accuracy"]:.2%}; matrix={entry["metrics"]["confusion_matrix"]}')
    (output / 'evaluation_metrics.json').write_text(json.dumps(metrics_output, indent=2), encoding='utf-8')
    (output / 'model_comparison_report.txt').write_text('\n'.join(report + ['', 'Generated images:'] + generated), encoding='utf-8')
    print(f'Finished: {output.resolve()}')
    for name in generated: print(f'  {name}')
    return output


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError, KeyError, TypeError) as error:
        raise SystemExit(f'Cannot generate held-out figures: {error}')
