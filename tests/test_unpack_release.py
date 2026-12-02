"""scripts/unpack_release.py on a pipeline-only release: only the runs it contains get a folder."""

import subprocess
import sys

from caoa.paths import REPO_ROOT


def write(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_pipeline_release_makes_no_empty_runs(tmp_path):
    rel, out = tmp_path / "release_v1", tmp_path / "outputs"
    for f in ("ckpt-best.pth", "config.yaml", "test_results.json", "train_log.json"):
        write(rel / "capcm/concat" / f, "{}")
    write(rel / "sem/model.pth")
    write(rel / "sem/results.json", "{}")
    write(rel / "ocam/final/seed777/config.yaml", "model: {}\n")
    write(rel / "ocam/final/seed777/model_final.pth")
    write(rel / "retrieval/config.yaml", "{}\n")
    write(rel / "retrieval/model_final.pth")
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts/unpack_release.py"), "--release", str(rel), "--outputs",
                    str(out)], check=True, capture_output=True, text=True)
    assert sorted(p.name for p in out.iterdir()) == ["capcm_concat", "ocam_final", "retrieval", "sem"]
    assert all(any(d.iterdir()) for d in out.iterdir())
    assert (out / "capcm_concat/ckpt-best.pth").is_symlink() and (out / "sem/model_recalibrated.pth").is_symlink()
