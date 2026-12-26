"""Two C terrain configurations for the unified controller. Local CPU inference only."""
from functools import partial
from pathlib import Path

from mc_rl.depth_gate import DepthGate, load_depth_infer
from mc_rl.terrain_review import TerrainReview
from mc_rl.terrain_round2 import SHA, backbone, classifier, features
from mc_rl.terrain_round3 import Round3Review, confirmed_depth

WEIGHTS = Path(__file__).resolve().parents[1] / 'weights'
VARIANTS = {'S3_DA': 'V1 + S3 + DA224 -> DA476', 'DA476': 'V1 + DA476'}
CONTROLLER = {
    'trunk.torchscript': '3c20ea4759b0ff3805fb7bcd286369706ca52ea3f4234978a9bd5c3dd6d879b2',
    'prey.torchscript': 'e197a99b2008c864ea7681418e46d0b27094db0f0e27074915ec925500ce6ae3',
}
SEGMENTATION = {
    'c3/model.safetensors': SHA,
    'c3/seg.pt': '6b4c08b09c5324aed599d4c15871977828018b7bb463c83de876a132eb807630',
}


def _validate(variant):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown C variant {variant!r}. Choose from {tuple(VARIANTS)}')


def manifest(variant):
    """File names relative to the weights directory for a complete agent."""
    _validate(variant)
    from scripts.depth_infer import FILES
    files = dict(CONTROLLER)
    files.update(('da2mc/' + name, sha) for name, (family, sha) in FILES.items()
                 if family == 'da2mc')
    if variant == 'S3_DA':
        files.update(SEGMENTATION)
    return files


def verify(weights, files):
    from scripts.depth_infer import digest
    for name, expected in files.items():
        path = Path(weights) / name
        if digest(path) != expected:
            raise ValueError(f'SHA-256 mismatch for {path}')


def _load_s3(root):
    """The trained segmentation head needs no experimental D3 depth head."""
    import torch
    verify(root, SEGMENTATION)
    encoder = backbone(root / 'c3/model.safetensors')
    head = classifier()
    head.load_state_dict(torch.load(root / 'c3/seg.pt', map_location='cpu', weights_only=True))
    head.eval().requires_grad_(False)

    @torch.inference_mode()
    def segment(frame):
        return head(features(encoder, frame)).softmax(1).T.reshape(-1, 128, 128).numpy()

    return segment


def _episode_sensor(review):
    # Unified agents replace WaterState on reset. Keep temporal evidence in this agent only.
    episode = None

    def observe(pov, s, pose, previous, water_state, distance, *, rgb=True):
        nonlocal episode
        if episode is not water_state:
            review.reset()
            episode = water_state
        return review(pov, s, pose, previous, water_state, distance, rgb=rgb)

    return observe


def attach(agent, variant, weights=WEIGHTS):
    """Install both hooks before the first decision of a U1 or U2 episode."""
    _validate(variant)
    root = Path(weights)
    infer = load_depth_infer(device='cpu', assets=root / 'da2mc')
    full = partial(infer, side=476)
    if variant == 'S3_DA':
        review = Round3Review(_load_s3(root))
        gate = confirmed_depth(partial(infer, side=224), full)
    else:
        review = TerrainReview()
        gate = DepthGate(full)
    agent.sensor = _episode_sensor(review)
    agent.depth_gate = gate
    return agent


def build_agent(variant, *, controller='U1', weights=WEIGHTS):
    """Construct the complete CPU agent, including the two TorchScript detectors."""
    from mc_rl.navigation_agent import build
    _validate(variant)
    if controller not in ('U1', 'U2'):
        raise ValueError('Expected U1 or U2')
    verify(weights, CONTROLLER)
    try:
        agent = build(controller, weights=weights, device='cpu')
    except KeyError as exc:
        if controller == 'U2' and exc.args == ('U2',):
            raise RuntimeError('U2 requires the terrain-baseline controller. See ROUTE4_C_MODELS.md') from exc
        raise
    return attach(agent, variant, weights)
