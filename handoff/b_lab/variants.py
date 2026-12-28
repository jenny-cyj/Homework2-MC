"""Ablate U3-C learning components without changing any controller class."""
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Switches:
    vision: bool = True
    p6: bool = True
    p7: bool = True
    water: bool = True

ARMS = {
    "Full": Switches(),
    "Rule": Switches(p6=False, p7=False),
    "Heuristic": Switches(False, False, False, False),
}

def build(flags, *, device="auto"):
    from mc_rl.p67_agent import _actor, _deployment_device, ROOT
    from mc_rl.p67_precision import FineCollector, GuardedHunt
    from mc_rl.p67_control import ControlDay
    from mc_rl.p6_bore import Bore
    from mc_rl.water_recovery import Recovery
    from mc_rl.p67_bvision import enable
    weights = ROOT / "weights"
    p6 = _actor(weights, "p6") if flags.p6 else None
    p7 = _actor(weights, "p7") if flags.p7 else None
    chosen = device
    def collect(item):
        return FineCollector(item, model=p6, device="cpu", learned_vision=flags.vision)
    def hunt():
        nonlocal chosen
        if not flags.vision:
            return GuardedHunt(model=p7, device="cpu", sam=False, learned_vision=False)
        if chosen == "auto":
            chosen = _deployment_device()
        return GuardedHunt(model=p7, device=chosen, sam=True, isolated=chosen=="cpu")
    day = ControlDay(lambda: collect("wood"), lambda: collect("coal"), hunt,
                     bore=Bore, device="cpu")
    if not flags.water:
        day.recovery = Recovery(None, None, heuristic=True)
    return enable(day, "V5.1" if flags.vision else "off")

def verify_factories():
    for name, flags in ARMS.items():
        a = build(flags, device="cpu")
        try:
            day = getattr(a, "_day", a)
            assert type(day).__name__ == "ControlDay"
            assert day.recovery is None if flags.water else day.recovery.water_actor is None
            assert (getattr(a, "vision_version", None) == "V5.1") == flags.vision
            for skill in ("wood", "coal", "hunt"):
                obj=day.factory[skill]()
                try:
                    assert type(obj).__name__ == ("GuardedHunt" if skill=="hunt" else "FineCollector")
                    assert (obj.driver is not None) == (flags.p7 if skill=="hunt" else flags.p6)
                    assert obj.learned_vision == flags.vision
                    if skill=="hunt":
                        assert obj.sam == obj.isolated == flags.vision
                    if skill=="wood":
                        assert (obj.trunk is not None) == flags.vision
                    if skill=="coal":
                        assert obj.review.learned_rank == flags.vision
                finally:
                    if hasattr(obj,"close"):
                        obj.close()
            print(name, flags, "OK", flush=True)
        finally:
            a.close()
