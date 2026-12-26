"""Build a teammate ZIP from the verified C weights and their upstream notices."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from mc_rl.terrain_c import WEIGHTS, manifest, verify
from scripts.depth_infer import digest

NOTICES = ('c3/LICENSE', 'da2mc/README.md')


def pack(weights, output):
    files = manifest('S3_DA')
    verify(weights, files)
    for name in NOTICES:
        files[name] = digest(weights / name)
    guide = Path(__file__).resolve().parents[1] / 'ROUTE4_C_MODELS.md'
    checksums = ''.join(f'{sha}  weights/{name}\n' for name, sha in sorted(files.items()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'x', compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for name in sorted(files):
            archive.write(weights / name, 'weights/' + name)
        archive.writestr('weights/C_SHA256SUMS', checksums)
        archive.write(guide, 'weights/README_C.md')
    with ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f'CRC check failed for {bad}')
    checksum = digest(output)
    output.with_name(output.name + '.sha256').write_text(f'{checksum}  {output.name}\n')
    print(f'{checksum}  {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    args = parser.parse_args()
    pack(args.weights, args.output)
