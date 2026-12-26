"""Run from the extracted snapshot before starting a new batch."""

from scripts.ppo_assets import install, ROOT

import numpy as np

from scripts.b_natural_probe import controller
from mc_rl.coal_vision import detect_filtered
from mc_rl.coal_scan import observe_with_far


def main():
    install()
    assert not detect_filtered(np.zeros((512, 512, 3), np.uint8))
    assert observe_with_far(np.zeros((512, 512, 3), np.uint8)) == ("none", None)
    rgb = controller("rgb", "coal", None)
    assert rgb.skills["mine"].minerals is detect_filtered
    assert controller("u2", "coal", None).skills["mine"].minerals is not detect_filtered
    assert controller("p3", "wood", None).actor is not None
    assert controller("w3", "water", None).blind_actor is not None
    from mc_rl.p5_navigation import Navigator

    assert (
        Navigator(
            "wood", "v2rgb", ROOT / "weights/visual_navigation_p5.torchscript"
        ).actor
        is not None
    )
    print("Checksums, RGB, U2, P3, P5 and W2/W3 OK")


if __name__ == "__main__":
    main()
