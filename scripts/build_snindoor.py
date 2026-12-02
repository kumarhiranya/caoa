"""SN-Indoor: simulated partial scans of the ShapeNetCore v2 CADs of 7 indoor synsets, for CAPCM training.

Writes `<shapenet>-augmented/<synset>/<model>/{0..7}.ply` (4,000 points each, 96 KB; 16 GB and 171,992 files for the
21,499 CADs) and the file list `<shapenet>/aug_train_test_splits.pkl` that `caoa.data.snindoor_dataset` reads. The
default recipe "cache" is how the SN-Indoor files were made: the training loader adds the crop and the noise at load
time. See docs/sn_indoor.md and `caoa.data.snindoor_generation`.

    uv sync --extra snindoor
    uv run python scripts/build_snindoor.py [--workers 8] [--seed 0] [--synsets 03001627 ...] [--limit N]
        [--recipe cache|notebook] [--out DIR] [--split-out FILE] [--no-split] [--overwrite]

Existing files are kept (an interrupted run resumes) unless --overwrite. Each sample has its own seed, derived from
--seed and the sample's identity, so the output doesn't depend on --workers.
"""

import argparse
import multiprocessing as mp
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from caoa.data import snindoor_generation as gen
from caoa.paths import load_paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synsets", nargs="+", default=list(gen.SYNSETS))
    parser.add_argument("--count", type=int, default=gen.COUNT, help="samples per CAD")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--recipe", choices=gen.RECIPES, default="cache")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="only the first N CADs (sorted by synset and id)")
    parser.add_argument("--out", type=Path, help="default: <shapenet>-augmented, where the loader reads")
    parser.add_argument("--split-out", type=Path, help="default: <shapenet>/aug_train_test_splits.pkl")
    parser.add_argument("--no-split", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="regenerate existing files; replace a different split")
    args = parser.parse_args()

    shapenet = load_paths().shapenet
    out = args.out or shapenet.parent / f"{shapenet.name}-augmented"
    models = [(s, m.name) for s in sorted(args.synsets) for m in sorted((shapenet / s).iterdir()) if m.is_dir()]
    models = models[: args.limit] if args.limit else models
    missing = [f"{s}/{m}" for s, m in models if not (shapenet / s / m / gen.CAD_FILE).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} CADs have no {gen.CAD_FILE}, e.g. {missing[:3]}")
    print(f"{len(models)} CADs x {args.count} samples, recipe {args.recipe}, seed {args.seed} -> {out}")

    jobs = dict(shapenet_root=shapenet, out_root=out, count=args.count, seed=args.seed, recipe=args.recipe,
                overwrite=args.overwrite)
    written = 0
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(gen.generate_cad, synset=s, model_id=m, **jobs) for s, m in models]
            for f in tqdm(as_completed(futures), total=len(futures), desc="CADs"):
                written += f.result()
    else:
        for s, m in tqdm(models, desc="CADs"):
            written += gen.generate_cad(synset=s, model_id=m, **jobs)
    print(f"{written} files written, {len(models) * args.count - written} already there")

    if args.no_split:
        return
    split, skipped = gen.build_split(shapenet, out)
    dst = args.split_out or shapenet / "aug_train_test_splits.pkl"
    sizes = {phase: len(pairs) for phase, pairs in split.items()}
    if dst.exists():
        with open(dst, "rb") as f:
            if pickle.load(f) == split:
                print(f"split unchanged: {dst} {sizes}")
                return
        if not args.overwrite:
            raise SystemExit(f"{dst} exists and differs from the files generated; use --overwrite to replace it")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        pickle.dump(split, f)
    print(f"split -> {dst} {sizes}; {skipped} split CADs without a CAD or generated files")


if __name__ == "__main__":
    main()
