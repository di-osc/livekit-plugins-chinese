import io
import json
import subprocess
from pathlib import Path
from urllib.error import HTTPError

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
        "a = 1",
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


@pytest.mark.parametrize(
    "outcome", ["summary", "unavailable", "empty", "english", "truncated"]
)
def test_model_summary_and_offline_fallback(history, monkeypatch, outcome):
    def infer(request, *, timeout):
        payload = json.loads(request.data)
        evidence = payload["messages"][-1]["content"]
        assert "Handle late speech" in evidence
        assert "在停声时补判末尾人声" in evidence
        assert "volcengine" not in evidence
        if outcome == "unavailable":
            raise HTTPError(request.full_url, 403, "disabled", {}, None)
        choice = {
            "finish_reason": "length" if outcome == "truncated" else "stop",
            "message": {
                "content": {"empty": "", "english": "- Added detection"}.get(
                    outcome, "- 支持停声补判。"
                )
            },
        }
        return io.BytesIO(json.dumps({"choices": [choice]}).encode())

    monkeypatch.setattr(history, "urlopen", infer)
    notes = history.render("duplexjev-detectors-v1.1", "org/project", "test-token")
    expected = "支持停声补判。" if outcome == "summary" else "在停声时补判末尾人声。"
    assert expected in notes
    assert "test-token" not in notes
