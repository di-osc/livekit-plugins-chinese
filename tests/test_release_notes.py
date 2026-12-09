import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def history(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import release_notes

    monkeypatch.chdir(tmp_path)

    def git(*args):
        subprocess.run(["git", *args], check=True, capture_output=True)

    def release(tag, path, contents, subject):
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(contents)
        git("add", ".")
        git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-m",
            subject,
        )
        git("tag", tag)

    git("init")
    release(
        "v1.0", "livekit-plugins/livekit-plugins-volcengine/a.py", "", "Initial version"
    )
    release("volcengine-v1.1", "examples/volcengine_old.py", "", "Volcengine example")
    release(
        "duplexjev-detectors-v1.1",
        "website/docs/plugins/duplexjev-detectors.mdx",
        "在停声时补判末尾人声。\n",
        "Handle late speech",
    )
    release("volcengine-v1.2", "examples/volcengine_new.py", "", "Add a new example")
    release(
        "v1.2",
        "livekit-plugins/livekit-plugins-volcengine/a.py",
        "class Detector:\n    def predict(self):\n        return True\n",
        "Update adapter",
    )
    return release_notes


@pytest.mark.parametrize(
    "tag,base,included,excluded",
    [
        ("duplexjev-detectors-v1.1", "v1.0", "在停声时补判末尾人声", "volcengine_old"),
        ("volcengine-v1.2", "volcengine-v1.1", "volcengine_new", "duplexjev"),
        ("v1.2", "v1.0", "volcengine_old", "查看首版源码"),
        ("v1.0", None, "查看首版源码", "/compare/"),
    ],
)
def test_notes_follow_tag_scope(history, tag, base, included, excluded):
    notes = history.render(tag, "org/project")
    assert included in notes and excluded not in notes
    if base:
        assert f"/compare/{base}...{tag}" in notes


def test_english_only_commit_reports_python_api_in_chinese(history):
    notes = history.render("v1.2", "org/project")
    assert "`a` 模块新增 `Detector`、`Detector.predict`" in notes


def test_preview_accepts_only_release_tags(history):
    with pytest.raises(ValueError, match="Invalid release tag"):
        history.render("HEAD~1", "org/project")
