import ast
import subprocess
from pathlib import Path

# Assemble policy tokens so the policy implementation itself passes the scan.
TOKENS = tuple(
    "".join(parts).encode()
    for parts in (
        ("chat", "gpt"),
        ("gem", "ini"),
        ("open", "ai"),
    )
)


def forbidden(data):
    return any(token in data.lower() for token in TOKENS)


def main():
    root = Path(__file__).resolve().parents[2]
    raw = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root,
    )
    paths = sorted(set(raw.split(b"\0")) - {b""})
    assert paths, "No files to check"
    for token in TOKENS:
        assert forbidden(token.upper())
    assert not forbidden(b"percentile_welch.py")
    for raw_path in paths:
        path = root / raw_path.decode("utf-8")
        if forbidden(raw_path):
            raise SystemExit(
                f"Naming policy violation in path: {path.relative_to(root)}"
            )
        if path.is_symlink() or not path.is_file():
            raise SystemExit(f"Unsupported repository entry: {path.relative_to(root)}")
        data = path.read_bytes()
        if forbidden(data):
            raise SystemExit(
                f"Naming policy violation in contents: {path.relative_to(root)}"
            )
        if path.suffix == ".py":
            ast.parse(data, filename=str(path))
        if path.suffix in {".py", ".toml", ".yml", ".yaml", ".md", ".txt"}:
            for i, line in enumerate(data.splitlines(), 1):
                if line.rstrip(b" \t") != line:
                    raise SystemExit(
                        f"Trailing whitespace: {path.relative_to(root)}:{i}"
                    )
    print(f"SOURCE_CHECKS=PASS files={len(paths)}")


if __name__ == "__main__":
    main()
