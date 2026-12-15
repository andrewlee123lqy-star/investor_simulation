"""Stage-3 offline training pipeline for the VTEHub neural portfolio models.

Algorithm: supervised behavior cloning / distillation of a transparent
value-liquidity ranking teacher into a small MLP.  The teacher is a linear
combination of the official v2 features; the student network learns the
attractiveness score with a sigmoid output and is validated on a disjoint seed
pool.  The blind test pool is never touched here.

Seed isolation:
    train       [1000, 1200)
    validation  [2000, 2050)
    blind test  [3000, 3300)   (used only by backtest_evaluator.py)

Each contiguous pool cycles normal / high_vol / supply_shock /
capacity_bottleneck / trend scenarios via market_sim.scenario_for_seed.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from market_sim import generate_market
from model_runtime import feature_config_hash, load_feature_config
from trading_env import FeaturePipeline

HERE = Path(__file__).resolve().parent


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def load_personas(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def seed_range(spec):
    return range(int(spec[0]), int(spec[1]))


def build_features(seeds, feature_config, feature_config_path, days, stocks):
    """Return the shared feature matrix and zeroed account-channel indices."""
    names = [item['name'] for item in feature_config['features']]
    zero_channels = set()
    # The config is shared by all personas; account channels are identified by name.
    for channel, name in enumerate(names):
        if name in ('cash_weight', 'position_weight'):
            zero_channels.add(channel)
    xs = []
    for seed in seeds:
        market = generate_market(seed, days=days, stocks=stocks)
        pipeline = FeaturePipeline(market, feature_config_path)
        values = pipeline.base[..., :pipeline.width].astype(np.float32).copy()
        for channel in zero_channels:
            values[:, :, channel] = 0.0
        values = np.where(np.isfinite(values), values, 0.0)
        xs.append(values.reshape(-1, pipeline.width))
    return np.concatenate(xs), sorted(zero_channels)


def teacher_targets(features, feature_config, persona, temperature):
    """Compute sigmoid(teacher raw score) for a persona over shared features."""
    names = [item['name'] for item in feature_config['features']]
    weights = {name: float(value) for name, value in persona['teacher']['weights'].items()}
    intercept = float(persona['teacher']['intercept'])
    raw = np.full(features.shape[0], intercept, dtype=np.float32)
    for name, weight in weights.items():
        raw += weight * features[:, names.index(name)]
    return sigmoid(temperature * raw).astype(np.float32), raw


class MLP:
    def __init__(self, widths, seed=0):
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for fan_in, fan_out in zip(widths[:-1], widths[1:]):
            # Xavier/Glorot for tanh; output layer is sigmoid.
            limit = math.sqrt(1.0 / fan_in)
            self.W.append(rng.normal(0.0, limit, (fan_in, fan_out)).astype(np.float32))
            self.b.append(np.zeros(fan_out, dtype=np.float32))

    def forward(self, x):
        activations = [x]
        for layer, (weights, bias) in enumerate(zip(self.W, self.b)):
            x = x @ weights + bias
            if layer < len(self.W) - 1:
                x = np.tanh(x)
            else:
                x = sigmoid(x)
            activations.append(x)
        return activations

    def predict(self, x):
        return self.forward(x)[-1][:, 0]

    def fit(self, train_x, train_y, val_x, val_y, epochs=40, batch_size=4096,
            learning_rate=2e-3, weight_decay=1e-4, patience=7, seed=0, log=print):
        moments = {
            'mW': [np.zeros_like(w) for w in self.W], 'vW': [np.zeros_like(w) for w in self.W],
            'mb': [np.zeros_like(b) for b in self.b], 'vb': [np.zeros_like(b) for b in self.b],
        }
        best = (float('inf'), [w.copy() for w in self.W], [b.copy() for b in self.b], 0)
        history = []
        t = 0
        rng = np.random.default_rng(seed)
        n = len(train_x)
        for epoch in range(epochs):
            started = time.perf_counter()
            order = rng.permutation(n)
            total_loss = 0.0
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                xb, yb = train_x[idx], train_y[idx]
                acts = self.forward(xb)
                t += 1
                delta = (acts[-1] - yb[:, None]) / len(idx)
                grads = []
                for layer in range(len(self.W) - 1, -1, -1):
                    grad_w = acts[layer].T @ delta + weight_decay * self.W[layer]
                    grad_b = delta.sum(axis=0)
                    grads.append((grad_w, grad_b))
                    if layer > 0:
                        delta = (delta @ self.W[layer].T) * (1.0 - acts[layer] ** 2)
                grads.reverse()
                for layer, (grad_w, grad_b) in enumerate(grads):
                    mW, vW = moments['mW'][layer], moments['vW'][layer]
                    mb, vb = moments['mb'][layer], moments['vb'][layer]
                    mW[:] = 0.9 * mW + 0.1 * grad_w
                    vW[:] = 0.999 * vW + 0.001 * grad_w * grad_w
                    mb[:] = 0.9 * mb + 0.1 * grad_b
                    vb[:] = 0.999 * vb + 0.001 * grad_b * grad_b
                    bias_correction = 1.0 - 0.9 ** t
                    variance_correction = 1.0 - 0.999 ** t
                    self.W[layer] -= learning_rate * (mW / bias_correction) / (np.sqrt(vW / variance_correction) + 1e-8)
                    self.b[layer] -= learning_rate * (mb / bias_correction) / (np.sqrt(vb / variance_correction) + 1e-8)
                total_loss += float(np.mean((acts[-1][:, 0] - yb) ** 2)) * len(idx)
            train_mse = total_loss / n
            val_pred = self.predict(val_x)
            val_mse = float(np.mean((val_pred - val_y) ** 2))
            history.append({'epoch': epoch + 1, 'train_mse': train_mse, 'val_mse': val_mse,
                            'seconds': round(time.perf_counter() - started, 3)})
            improved = val_mse < best[0] - 1e-7
            if improved:
                best = (val_mse, [w.copy() for w in self.W], [b.copy() for b in self.b], epoch + 1)
            log(f'  epoch {epoch + 1:02d} train_mse={train_mse:.6f} val_mse={val_mse:.6f}'
                + (' *' if improved else ''))
            if epoch + 1 - best[3] >= patience:
                log(f'  early stop at epoch {epoch + 1} (best epoch {best[3]})')
                break
        self.W, self.b = best[1], best[2]
        return {'best_epoch': best[3], 'best_val_mse': best[0], 'history': history}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--personas', type=Path, default=HERE / 'personas.json')
    parser.add_argument('--feature-config', type=Path, default=None)
    parser.add_argument('--artifacts', type=Path, default=HERE / 'artifacts')
    parser.add_argument('--days', type=int, default=120)
    parser.add_argument('--stocks', type=int, default=32)
    parser.add_argument('--only', nargs='*', help='persona ids to train (default: all)')
    parser.add_argument('--epochs', type=int, default=None)
    args = parser.parse_args()
    config = load_personas(args.personas)
    feature_path = args.feature_config or (HERE / config['feature_config'])
    feature_config = load_feature_config(feature_path)
    names = [item['name'] for item in feature_config['features']]
    train_seeds = seed_range(config['seed_pools']['train'])
    val_seeds = seed_range(config['seed_pools']['validation'])
    train_dir = args.artifacts / 'training'
    train_dir.mkdir(parents=True, exist_ok=True)
    training = config['training']
    epochs = args.epochs if args.epochs is not None else int(training['epochs'])
    only = set(args.only or [persona['id'] for persona in config['personas']])
    started = time.perf_counter()
    summary = []
    print('building shared train/validation feature matrices')
    train_x, zero_channels = build_features(train_seeds, feature_config, feature_path, args.days, args.stocks)
    val_x, _ = build_features(val_seeds, feature_config, feature_path, args.days, args.stocks)
    mean = train_x.mean(axis=0).astype(np.float32)
    std = train_x.std(axis=0).astype(np.float32)
    std = np.where(std > 1e-6, std, 1.0).astype(np.float32)
    for channel in zero_channels:
        mean[channel] = 0.0
        std[channel] = 1.0
    train_n = (train_x - mean) / std
    val_n = (val_x - mean) / std
    print(f'shared matrices: train={train_x.shape}, validation={val_x.shape}, zero_channels={zero_channels}')
    for persona in config['personas']:
        if persona['id'] not in only:
            continue
        print(f'[{persona["id"]}] {persona["name"]}: build teacher targets and train')
        tr_y, tr_raw = teacher_targets(train_x, feature_config, persona, float(config['teacher_temperature']))
        va_y, va_raw = teacher_targets(val_x, feature_config, persona, float(config['teacher_temperature']))
        tr_x = train_x
        va_x = val_x
        tr_n = train_n
        va_n = val_n
        widths = [int(value) for value in config['architecture']]
        if widths[0] != len(names):
            raise ValueError('architecture input width must equal feature count')
        mlp = MLP(widths, seed=int(training['seed']))
        print(f'[{persona["id"]}] train {tr_x.shape[0]} rows, validation {va_x.shape[0]} rows,'
              f' teacher MSE baseline {np.var(va_y):.6f}')
        fitted = mlp.fit(tr_n, tr_y, va_n, va_y, epochs=epochs,
                         batch_size=int(training['batch_size']),
                         learning_rate=float(training['learning_rate']),
                         weight_decay=float(training['weight_decay']),
                         patience=int(training['patience']), seed=int(training['seed']))
        # Account channels were held at zero during training; make the contract explicit.
        for channel in zero_channels:
            mlp.W[0][channel, :] = 0.0
        arrays = {'mean': mean, 'std': std}
        for layer, (weights, bias) in enumerate(zip(mlp.W, mlp.b)):
            arrays[f'W{layer}'] = weights
            arrays[f'b{layer}'] = bias
        np.savez(train_dir / f'{persona["id"]}_checkpoint.npz', **arrays)
        report = {
            'persona_id': persona['id'], 'persona_name': persona['name'],
            'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'feature_config': str(feature_path.name),
            'feature_config_hash': feature_config_hash(feature_config),
            'seed_pools': config['seed_pools'], 'scenario_cycle': config['scenario_cycle'],
            'teacher': persona['teacher'], 'teacher_temperature': config['teacher_temperature'],
            'portfolio': persona['portfolio'],
            'zero_channels': [int(value) for value in zero_channels],
            'architecture': widths, 'hidden_activations': config['hidden_activations'],
            'output_activation': config['output_activation'],
            'training': {**training, **{'epochs_requested': epochs}},
            'metrics': {
                'train_rows': int(len(tr_x)), 'validation_rows': int(len(va_x)),
                'teacher_val_mse_baseline': float(np.var(va_y)),
                'best_epoch': fitted['best_epoch'], 'best_val_mse': fitted['best_val_mse'],
                'val_r2': float(1.0 - fitted['best_val_mse'] / np.var(va_y)),
            },
            'history': fitted['history'],
        }
        with (train_dir / f'{persona["id"]}_training.json').open('w', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        summary.append({k: report[k] for k in ('persona_id', 'persona_name', 'metrics')})
        print(f'[{persona["id"]}] best epoch {fitted["best_epoch"]},'
              f' val MSE {fitted["best_val_mse"]:.6f}, R2 {report["metrics"]["val_r2"]:.4f}')
    with (train_dir / 'training_summary.json').open('w', encoding='utf-8') as stream:
        json.dump({'seed_pools': config['seed_pools'], 'personas': summary,
                   'elapsed_seconds': round(time.perf_counter() - started, 2)}, stream,
                  ensure_ascii=False, indent=2)
    print(f'Done in {time.perf_counter() - started:.1f}s: {train_dir}')


if __name__ == '__main__':
    main()
