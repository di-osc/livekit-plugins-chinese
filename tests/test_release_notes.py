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
    for plugin in ("aliyun", "dify", "duplexjev-detectors", "flashtts", "volcengine"):
        directory = tmp_path / f"livekit-plugins/livekit-plugins-{plugin}"
        directory.mkdir(parents=True)
        package_name = "difyai" if plugin == "dify" else plugin
        (directory / "pyproject.toml").write_text(
            f'[project]\nname = "livekit-plugins-{package_name}"\n', encoding="utf-8"
        )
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
    for plugin in ("aliyun", "dify", "flashtts"):
        release(
            f"{plugin}-v1.3",
            f"website/docs/plugins/{plugin}.mdx",
            f"{plugin} 支持新增语音接口。\n",
            "新增语音接口。",
        )
    git("tag", "unknown-v1.3")
    release(
        "new-plugin-v1.3",
        "livekit-plugins/livekit-plugins-new-plugin/pyproject.toml",
        '[project]\nname = "livekit-plugins-new-plugin"\n',
        "Add a new plugin",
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


@pytest.mark.parametrize("plugin", ["aliyun", "dify", "flashtts"])
def test_other_plugins_are_independently_releasable(history, plugin):
    tag = f"{plugin}-v1.3"
    assert history.release_scope(tag) == (
        plugin,
        "1.3",
        [f"livekit-plugins/livekit-plugins-{plugin}"],
    )
    notes = history.render(tag, "org/project")
    assert "新增语音接口" in notes
    assert f"/compare/v1.2...{tag}" in notes


def test_workspace_release_includes_each_plugin(history):
    notes = history.render("v1.2", "org/project")
    assert {
        line.removeprefix("### ")
        for line in notes.splitlines()
        if line.startswith("### ")
    } == {"aliyun", "dify", "duplexjev-detectors", "flashtts", "volcengine"}


def test_unknown_plugin_tag_is_rejected(history):
    with pytest.raises(ValueError, match="No plugin package"):
        history.release_scope("unknown-v1.3")


def test_new_plugin_has_no_previous_release(history):
    notes = history.render("new-plugin-v1.3", "org/project")
    assert "查看首版源码" in notes
    assert "/compare/" not in notes
