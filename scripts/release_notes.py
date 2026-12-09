"""Generate the Chinese body of a GitHub Release from the tagged Git history."""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
from difflib import get_close_matches
from pathlib import Path
from urllib.parse import quote


PLUGIN_ROOT = "livekit-plugins/"
PACKAGE_PREFIX = f"{PLUGIN_ROOT}livekit-plugins-"


def git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], text=True, stdin=subprocess.DEVNULL
    ).rstrip("\n")


def previous_release(tag: str, plugin: str) -> str | None:
    patterns = ["--match", "v[0-9]*"]
    if plugin:
        patterns.extend(["--match", f"{plugin}-v[0-9]*"])
    manifest = f"{PACKAGE_PREFIX}{plugin}/pyproject.toml"
    ref = f"refs/tags/{tag}"
    while parents := git("rev-list", "--parents", "-n1", ref).split()[1:]:
        # Starting at the parent excludes other tags on this release's commit.
        previous = git(
            "describe", "--tags", "--abbrev=0", "--always", *patterns, parents[0]
        )
        if not previous.startswith(("v", f"{plugin}-v")):
            return None
        ref = f"refs/tags/{previous}"
        if not plugin or git("ls-tree", "--name-only", ref, "--", manifest):
            return previous
    return None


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


def release_scope(tag: str) -> tuple[str, str, list[str]]:
    match = re.fullmatch(r"(?:([a-z][a-z0-9-]*)-)?v([0-9][A-Za-z0-9.+!-]*)", tag)
    if not match:
        raise ValueError(f"Invalid release tag: {tag}")
    plugin, version = match.groups(default="")
    manifests = git(
        "ls-tree", "-r", "--name-only", f"refs/tags/{tag}^{{commit}}", "--", PLUGIN_ROOT
    )
    packages = [
        path.removesuffix("/pyproject.toml")
        for path in manifests.splitlines()
        if re.fullmatch(rf"{PACKAGE_PREFIX}[a-z][a-z0-9-]*/pyproject\.toml", path)
    ]
    if plugin:
        packages = [path for path in packages if path == f"{PACKAGE_PREFIX}{plugin}"]
    if not packages:
        raise ValueError(f"No plugin package found for release tag: {tag}")
    return plugin, version, packages


def plugin_paths(package: str) -> list[str]:
    plugin = package.removeprefix(PACKAGE_PREFIX)
    slug = plugin.replace("-", "_")
    return [
        package,
        f"examples/{slug}*",
        f"tests/test_{slug}*",
        f"website/docs/plugins/{plugin}.mdx",
    ]


def change_bullets(base: str, tag: str, revision: str, paths: list[str]) -> list[str]:
    changes = git("diff", "--no-renames", "--name-status", base, tag, "--", *paths)
    commits = git("log", "-40", "--no-merges", "--format=%s", revision, "--", *paths)
    docs = [p for p in paths if p.startswith(("website/docs", ":(exclude)"))]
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
    return bullets


def render(
    tag: str, repository: str, scope: tuple[str, str, list[str]] | None = None
) -> str:
    plugin, version, packages = scope if scope is not None else release_scope(tag)
    previous = previous_release(tag, plugin)
    base = previous or git("hash-object", "-t", "tree", "--stdin")
    revision = f"{previous}..{tag}" if previous else tag
    title = f"`{plugin}` 插件" if plugin else "LiveKit 中文插件"
    body = [f"## {title} {version} 更新说明"]
    for package in packages:
        if not plugin:
            body.extend(["", f"### {package.removeprefix(PACKAGE_PREFIX)}"])
        bullets = change_bullets(base, tag, revision, plugin_paths(package))
        body.extend(["", *(bullets or ["- 自上一版以来无文件变更。"])])
    if not plugin:
        shared_paths = [
            PLUGIN_ROOT,
            "examples",
            "website/docs",
            "tests",
            "pyproject.toml",
            "uv.lock",
        ]
        for package in packages:
            shared_paths.extend(f":(exclude){p}" for p in plugin_paths(package))
        shared = change_bullets(base, tag, revision, shared_paths)
        if shared:
            body.extend(["", "### 其他仓库变更", "", *shared])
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
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args()
    scope = release_scope(args.tag)
    args.output.write_text(render(args.tag, args.repository, scope), encoding="utf-8")
    if args.github_output is not None:
        _, version, packages = scope
        with args.github_output.open("a", encoding="utf-8") as output:
            print(f"version={version}", file=output)
            print(f"package_dirs={' '.join(packages)}", file=output)
