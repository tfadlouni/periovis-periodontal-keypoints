from pathlib import Path

import pytest

from scripts.package_run import REQUIRED_ARTIFACTS, package_run


def test_packager_rejects_each_missing_required_artifact(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for name in REQUIRED_ARTIFACTS:
        (run_dir / name).write_text("placeholder", encoding="utf-8")
    for missing in REQUIRED_ARTIFACTS:
        target = run_dir / missing
        target.unlink()
        with pytest.raises(FileNotFoundError, match=missing.replace(".", r"\.")):
            package_run(run_dir, tmp_path / f"package-{missing}")
        target.write_text("placeholder", encoding="utf-8")


def test_packager_excludes_radiographs_and_writes_hash_manifest(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for name in REQUIRED_ARTIFACTS:
        (run_dir / name).write_text("placeholder", encoding="utf-8")
    (run_dir / "best_prck005.pt").write_bytes(b"weights")
    (run_dir / "patient_image.png").write_bytes(b"protected")
    destination = package_run(run_dir, tmp_path / "package")
    assert (destination / "best_prck005.pt").exists()
    assert not (destination / "patient_image.png").exists()
    assert (destination / "package_manifest.sha256").exists()
