"""Build a restartable, 10 Hz training cache without modifying original data."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fold_env.diffusion_data import build_cache

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/shared_diffusion_v1.json')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    reference = None
    if config.get('material_response'):
        contract = Path('outputs/fold_response_v1/world_branches/contract.json')
        reference = json.loads(contract.read_text())['source']
    index = build_cache(config['dataset'], config['cache'], config['control_stride'], reference=reference)
    print(json.dumps(dict(ready=True, episodes=len(index['episodes']), works=index['train_works'])), flush=True)
