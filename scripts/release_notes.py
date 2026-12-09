"""Generate the Chinese body of a GitHub Release from the tagged Git history."""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
from difflib import get_close_matches
from pathlib import Path
from urllib.parse import quote


def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], text=True, stdin=subprocess.DEVNULL
    ).rstrip("\n")


def previous_release(tag: str, plugin: str) -> str | None:
    parents = git("rev-list", "--parents", "-n1", tag).split()[1:]
    if not parents:
        return None
    # Starting at the parent also excludes other tags on this release's commit.
    patterns = ["--match", "v[0-9]*"]
    if plugin:
        patterns.extend(["--match", f"{plugin}-v[0-9]*"])
    previous = git(
        "describe", "--tags", "--abbrev=0", "--always", *patterns, parents[0]
    )
    return previous if previous.startswith(("v", f"{plugin}-v")) else None


def public_definitions(source: str) -> dict[str, str] | None:
    """Compare syntax rather than line offsets, formatting or comments."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Older or newer Python syntax can still be reported in the file summary.
        return None
    definitions = {}
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in tree.body:
        if isinstance(node, functions) and not node.name.startswith("_"):
            definitions[node.name] = ast.dump(node)
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            definitions[node.name] = ", ".join(ast.unparse(base) for base in node.bases)
            for method in node.body:
                if isinstance(method, functions) and (
                    not method.name.startswith("_") or method.name == "__init__"
                ):
                    definitions[f"{node.name}.{method.name}"] = ast.dump(method)
    return definitions


def python_changes(base: str, tag: str, changes: str) -> list[str]:
    bullets = []
    for row in changes.splitlines():
        status, path = row.split("\t", 1)
        if (
            status not in ("A", "M", "D")
            or not path.startswith("livekit-plugins/")
            or not path.endswith(".py")
            or path.endswith("/version.py")
        ):
            continue
        old = public_definitions(git("show", f"{base}:{path}")) if status != "A" else {}
        new = public_definitions(git("show", f"{tag}:{path}")) if status != "D" else {}
        if old is None or new is None:
            continue
        for verb, names in (
            ("新增", new.keys() - old.keys()),
            ("移除", old.keys() - new.keys()),
            (
                "更新",
                {name for name in old.keys() & new.keys() if old[name] != new[name]},
            ),
        ):
            if names:
                items = "、".join(f"`{name}`" for name in sorted(names)[:5])
                suffix = f" 等 {len(names)} 项" if len(names) > 5 else ""
                bullets.append(f"- `{Path(path).stem}` 模块{verb} {items}{suffix}。")
    return bullets


def render(tag: str, repository: str) -> str:
    match = re.fullmatch(r"(?:([a-z][a-z0-9-]*)-)?v([0-9][A-Za-z0-9.+!-]*)", tag)
    if not match:
        raise ValueError(f"Invalid release tag: {tag}")
    plugin, version = match.groups(default="")
    git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}")
    previous = previous_release(tag, plugin)
    base = previous or git("hash-object", "-t", "tree", "--stdin")
    revision = f"{previous}..{tag}" if previous else tag
    if plugin:
        slug = plugin.replace("-", "_")
        paths = [
            f"livekit-plugins/livekit-plugins-{plugin}",
            f"examples/{slug}*",
            f"tests/test_{slug}*",
            f"website/docs/plugins/{plugin}.mdx",
        ]
    else:
        paths = [
            "livekit-plugins",
            "examples",
            "website/docs",
            "tests",
            "pyproject.toml",
        ]

    changes = git("diff", "--no-renames", "--name-status", base, tag, "--", *paths)
    commits = git("log", "-40", "--no-merges", "--format=%s", revision, "--", *paths)
    docs = [p for p in paths if p.startswith("website/docs")]
    doc_diff = git("diff", "-U0", base, tag, "--", *docs)
    subjects = [s for s in commits.splitlines() if re.search(r"[\u4e00-\u9fff]", s)]
    paragraphs = []
    for hunk in re.split(r"^@@", doc_diff, flags=re.MULTILINE):
        old = [s[1:] for s in hunk.splitlines() if s.startswith("-")]
        for line in hunk.splitlines():
            if (
                re.match(r"^\+[\u4e00-\u9fff]", line)
                and line.endswith("。")
                and len(line) < 350
                and not any(m in line for m in ("<", "](", "{"))
                and not get_close_matches(line[1:], old, n=1, cutoff=0.85)
            ):
                paragraphs.append(line[1:])
    bullets = [f"- {s}" for s in list(dict.fromkeys(subjects + paragraphs))[:4]]
    bullets.extend(python_changes(base, tag, changes))
    for status, verb in (
        ("A", "新增"),
        ("M", "更新"),
        ("D", "移除"),
        ("T", "变更类型"),
    ):
        names = [
            row.split("\t", 1)[1]
            for row in changes.splitlines()
            if row.startswith(status + "\t")
        ]
        if names:
            examples = "、".join(f"`{name}`" for name in names[:6])
            suffix = f" 等 {len(names)} 个文件" if len(names) > 6 else ""
            bullets.append(f"- {verb} {examples}{suffix}。")
    title = f"`{plugin}` 插件" if plugin else "LiveKit 中文插件"
    if not bullets:
        bullets = ["- 本次发布范围内的文件与比较基线一致。"]
    body = [f"## {title} {version} 更新说明", "", *bullets]
    url = f"https://github.com/{repository}"
    if previous:
        body.extend(
            [
                "",
                f"[查看 {previous} 至本版的完整差异]({url}/compare/{quote(previous, safe='')}...{quote(tag, safe='')})",
            ]
        )
    else:
        body.extend(["", f"[查看首版源码]({url}/tree/{quote(tag, safe='')})"])
    return "\n".join(body) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("repository", help="GitHub owner/repo")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        render(args.tag, args.repository),
        encoding="utf-8",
    )
