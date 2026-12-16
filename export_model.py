"""Export trained Stage-3 checkpoints to the C#-readable model_export.json format.

Also writes forward_vectors.json: real feature rows (with deliberately non-zero
account channels) and the expected single-precision outputs.  The
forward_parity/ C# project reads the same JSON files and verifies the <=1e-5
cross-language tolerance.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from market_sim import generate_market
from model_runtime import ExportedModel, feature_config_hash, load_feature_config
from train_pipeline import load_personas
from trading_env import FeaturePipeline

HERE = Path(__file__).resolve().parent


def build_payload(persona, config, training, feature_config, feature_path, arrays, weights, biases):
    names = [item['name'] for item in feature_config['features']]
    hidden = list(config['hidden_activations'])
    layers = []
    for index, (weight, bias) in enumerate(zip(weights, biases)):
        is_output = index == len(weights) - 1
        layers.append({
            'type': 'dense',
            'activation': config['output_activation'] if is_output else hidden[index],
            'in_features': int(weight.shape[0]),
            'out_features': int(weight.shape[1]),
            'weights': [[float(value) for value in row] for row in weight],
            'bias': [float(value) for value in bias],
        })
    return {
        'schema_version': 1,
        'model_id': f'vte-{persona["id"]}-v1',
        'persona_name': persona['id'],
        'persona_label': persona['name'],
        'display_name': persona.get('display_name', persona['name']),
        'variant': persona.get('variant', persona['name']),
        'style_id': persona.get('style_id', persona['id']),
        'style_label': persona.get('style_label', persona['name']),
        'style_label_en': persona.get('style_label_en', persona['id']),
        'description': persona['description'],
        'action_mode': 'continuous',
        'output_activation': config['output_activation'],
        'output_meaning': 'attractiveness_score',
        'feature_config': feature_path.name,
        'feature_config_hash': feature_config_hash(feature_config),
        'feature_names': names,
        'input_dim': len(names),
        'preprocessing': {
            'type': 'standardize',
            'mean': [float(value) for value in arrays['mean']],
            'std': [float(value) for value in arrays['std']],
            'zero_channels': [int(value) for value in training.get('zero_channels', config.get('zero_channels', [7, 8]))],
            'missing_value': float(feature_config['missing_value']),
            'clip': [list(map(float, feature['clip'])) for feature in feature_config['features']],
        },
        'portfolio': dict(persona['portfolio']),
        'layers': layers,
        'teacher': persona['teacher'],
        'training': {
            'algorithm': 'supervised behavior cloning / distillation of the ranking teacher',
            'seed_pools': config['seed_pools'],
            'scenario_cycle': config['scenario_cycle'],
            'teacher_temperature': config['teacher_temperature'],
            'best_epoch': training['metrics']['best_epoch'],
            'best_val_mse': training['metrics']['best_val_mse'],
            'val_r2': training['metrics']['val_r2'],
            'train_rows': training['metrics']['train_rows'],
            'validation_rows': training['metrics']['validation_rows'],
            'feature_config_canonical_sha256': feature_config_hash(feature_config),
        },
        'exported_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }


def make_test_vectors(feature_path, models, count=6):
    feature_config = load_feature_config(feature_path)
    names = [item['name'] for item in feature_config['features']]
    market = generate_market(2000, days=120, stocks=32)
    pipeline = FeaturePipeline(market, feature_path)
    base = pipeline.base[..., :pipeline.width].astype(np.float32)
    rows = [0, 15, 40, 70, 95, 119][:count]
    stocks = [0, 3, 7, 12, 19, 26][:count]
    inputs = []
    for row, stock in zip(rows, stocks):
        vector = base[row, stock].copy()
        # Deliberately set account channels non-zero to verify zero_channels handling.
        if 'cash_weight' in names:
            vector[names.index('cash_weight')] = 0.17
        if 'position_weight' in names:
            vector[names.index('position_weight')] = 0.43
        inputs.append([float(value) for value in vector])
    vectors = []
    for model_id, model in models.items():
        raw = model.forward_raw(np.asarray(inputs, dtype=np.float32))
        for index, (vector, expected) in enumerate(zip(inputs, raw[:, 0])):
            vectors.append({
                'model_id': model_id,
                'case': index,
                'input': vector,
                'expected': float(expected),
            })
    return {'description': 'Raw feature vectors; forward must apply zero_channels then standardize, then dense layers.',
            'tolerance': 1e-5,
            'cases': vectors}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--personas', type=Path, default=HERE / 'personas.json')
    parser.add_argument('--artifacts', type=Path, default=HERE / 'artifacts')
    parser.add_argument('--only', nargs='*')
    args = parser.parse_args()
    config = load_personas(args.personas)
    feature_path = HERE / config['feature_config']
    feature_config = load_feature_config(feature_path)
    artifacts = args.artifacts.resolve()
    train_dir = artifacts / 'training'
    model_dir = artifacts / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    only = set(args.only or [persona['id'] for persona in config['personas']])
    models = {}
    exported = []
    for persona in config['personas']:
        if persona['id'] not in only:
            continue
        checkpoint_path = train_dir / f'{persona["id"]}_checkpoint.npz'
        training_path = train_dir / f'{persona["id"]}_training.json'
        if not checkpoint_path.exists():
            raise FileNotFoundError(f'Missing checkpoint {checkpoint_path}; run train_pipeline.py first')
        arrays = np.load(checkpoint_path, allow_pickle=False)
        training = json.loads(training_path.read_text(encoding='utf-8'))
        weights, biases = [], []
        layer = 0
        while f'W{layer}' in arrays:
            weights.append(arrays[f'W{layer}'])
            biases.append(arrays[f'b{layer}'])
            layer += 1
        payload = build_payload(persona, config, training, feature_config, feature_path, arrays, weights, biases)
        path = model_dir / f'{persona["id"]}_model_export.json'
        with path.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
        model = ExportedModel(payload)
        models[payload['model_id']] = model
        exported.append({
            'persona': persona['id'],
            'model_id': payload['model_id'],
            'display_name': payload['display_name'],
            'variant': payload['variant'],
            'style_id': payload['style_id'],
            'style_label': payload['style_label'],
            'style_label_en': payload['style_label_en'],
            'description': payload['description'],
            'portfolio': payload['portfolio'],
            'file': path.name,
            'path': str(path.relative_to(HERE)),
            'feature_config_hash': payload['feature_config_hash'],
        })
        print(f'exported {path} ({path.stat().st_size} bytes)')
    vectors = make_test_vectors(feature_path, models)
    vector_path = artifacts / 'forward_vectors.json'
    with vector_path.open('w', encoding='utf-8') as stream:
        json.dump(vectors, stream, ensure_ascii=False, indent=2)
    recommended = config.get('recommended') or config['personas'][0]['id']
    styles = []
    for style in config.get('styles', []):
        styles.append({
            'style_id': style['id'], 'style_label': style['label'],
            'style_label_en': style.get('label_en', style['id']),
            'description': style.get('description', ''),
            'model_count': sum(1 for item in exported if item['style_id'] == style['id']),
        })
    manifest_path = model_dir / 'manifest.json'
    with manifest_path.open('w', encoding='utf-8') as stream:
        json.dump({'models': exported, 'recommended': recommended,
                   'model_count': len(exported), 'style_groups': styles,
                   'feature_config': feature_path.name,
                   'feature_config_hash': feature_config_hash(feature_config),
                   'forward_vectors': str(vector_path.relative_to(HERE))},
                  stream, ensure_ascii=False, indent=2)
    # Convenience alias for the recommended model (does not replace per-persona files).
    recommended = model_dir / 'model_export.json'
    source = model_dir / f'{config.get("recommended") or config["personas"][0]["id"]}_model_export.json'
    if source.exists():
        recommended.write_bytes(source.read_bytes())
    print(f'wrote {vector_path} and {manifest_path}')


if __name__ == '__main__':
    main()
