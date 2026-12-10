"""Run the tests a change can reach - not all of them every time.

    python -m tools.quicktest                       what changed since the last commit (the working tree)
    python -m tools.quicktest --since origin/main   ... and everything committed since then
    python -m tools.quicktest handwriter/gui.py     the tests of the files named
    python -m tools.quicktest --all                 every test
    options:  --jobs N   so many test files at a time (default 4)
              --list     only say which test files would run, and why

The whole suite takes twenty minutes one test after the other, most of it in a handful of tests
that go through the whole handwriting library - and a change of the window cannot break the
assembly of words.  Which tests CAN a change break?  A test file reaches every module it imports,
what those import, and so on (read from the source; an import inside a function counts too).  A
changed module asks for the test files that reach it; a changed test file for itself; a changed
file that is no Python module (the manifest, FORMAT.md ...) for the test files that name it.  That
errs to the safe side: a module deep down (the layout, the library) is reached by most tests, a
leaf (the window, the row finder) by a few.

The test files chosen are run side by side, each in a process of its own (no test writes outside
its temporary folder), the longest first: the whole suite takes as long as its longest file.

What this cannot know: a test that fails because of something no import shows.  So the whole
suite (``--all``) is run before work is handed over that touched more than a leaf."""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMES = ROOT / "out" / "quicktest_times.json"  # how long every test file took last time (for the order)
EVERYTHING = {"tools/quicktest.py", "tests/conftest.py", "pytest.ini", "pyproject.toml", "requirements.txt"}  # a change here: all tests
ALWAYS = "tests/test_repo.py"  # looks at every text file of the repository


def sources(root: Path = ROOT) -> dict[str, Path]:
    """Every Python module of the project: name -> file.  Test files and their helpers go by
    their bare names (the tests import each other so)."""
    out: dict[str, Path] = {}
    for top in ("handwriter", "tools"):
        for f in sorted((root / top).rglob("*.py")):
            parts = f.relative_to(root).with_suffix("").parts
            out[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = f
    for f in sorted((root / "tests").glob("*.py")):
        out[f.stem] = f
    return out


def imports_of(path: Path, name: str, known: dict[str, Path]) -> set[str]:
    """The project modules a file imports (anywhere in it)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    except (SyntaxError, UnicodeDecodeError):
        return set()
    package = name if path.name == "__init__.py" else name.rpartition(".")[0]
    found: set[str] = set()

    def add(module: str) -> None:
        parts = module.split(".")
        for k in range(len(parts), 0, -1):  # (import a.b.c also runs a and a.b)
            if ".".join(parts[:k]) in known:
                found.add(".".join(parts[:k]))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = package.split(".") if package else []
            if node.level:
                base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            if module:
                add(module)
            for alias in node.names:
                add(f"{module}.{alias.name}" if module else alias.name)
    found.discard(name)
    return found


def reach(known: dict[str, Path] | None = None) -> dict[str, set[str]]:
    """For every test file (by module name): the modules it reaches."""
    known = known or sources()
    direct = {name: imports_of(path, name, known) for name, path in known.items()}
    out: dict[str, set[str]] = {}
    for name, path in known.items():
        if not (path.parent.name == "tests" and name.startswith("test_")):
            continue
        seen, todo = {name}, [name]
        while todo:
            for m in direct.get(todo.pop(), ()):
                if m not in seen:
                    seen.add(m)
                    todo.append(m)
        out[name] = seen
    return out


def changed(since: str | None = None, root: Path = ROOT) -> list[str]:
    """The files that differ from the last commit (also new ones); with ``since`` also what was
    committed after that revision.  Paths from the root of the repository, forward slashes."""
    def git(*args: str) -> list[str]:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True)
        return [p for p in r.stdout.decode("utf-8", "replace").split("\0") if p]
    files = {entry[3:] for entry in git("status", "--porcelain", "-z", "--untracked-files=all")}
    if since:
        files |= set(git("diff", "--name-only", "-z", f"{since}...HEAD"))
    return sorted(f.replace("\\", "/") for f in files)


def choose(files: list[str], root: Path = ROOT) -> dict[str, list[str]]:
    """Test file -> why it is run (the changed files that reach it)."""
    known = sources(root)
    by_file = {p.relative_to(root).as_posix(): name for name, p in known.items()}
    reached = reach(known)
    tests = {name: known[name].relative_to(root).as_posix() for name in reached}
    texts = {name: known[name].read_text(encoding="utf-8-sig") for name in reached}
    out: dict[str, list[str]] = {}

    def want(test_file: str, why: str) -> None:
        out.setdefault(test_file, [])
        if why not in out[test_file]:
            out[test_file].append(why)

    for f in files:
        if f in EVERYTHING:
            for t in tests.values():
                want(t, f)
        elif f in by_file:
            module = by_file[f]
            for name, t in tests.items():
                if module == name or module in reached[name]:
                    want(t, f)
        elif (root / f).suffix == ".py":
            continue  # (a script that is no module of the project: no test knows it)
        else:
            base = f.rsplit("/", 1)[-1]
            for name, t in tests.items():
                if base in texts[name] or f in texts[name]:
                    want(t, f)
        if (root / ALWAYS).exists() and not f.startswith("tests/"):
            want(ALWAYS, f)
    return dict(sorted(out.items()))


def run(test_files: list[str], jobs: int = 4, root: Path = ROOT) -> bool:
    """Run the test files side by side; say how each went.  True if nothing failed."""
    try:
        took = json.loads(TIMES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        took = {}
    order = sorted(test_files, key=lambda f: -float(took.get(f, 1e6)))  # (the longest first; a new one before all)

    def one(f: str) -> tuple[str, int, str, float]:
        t = time.time()
        r = subprocess.run([sys.executable, "-m", "pytest", f, "-q", "-p", "no:cacheprovider"], cwd=root, capture_output=True)
        return f, r.returncode, r.stdout.decode("utf-8", "replace") + r.stderr.decode("utf-8", "replace"), time.time() - t

    start, good = time.time(), True
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for done in as_completed([pool.submit(one, f) for f in order]):
            f, code, text, seconds = done.result()
            lines = [ln for ln in text.strip().splitlines() if ln.strip()]
            last = lines[-1].strip("= ") if lines else "no output"
            took[f] = round(seconds, 1)
            ok = code in (0, 5)  # (5: no test collected - a file of helpers only)
            good = good and ok
            print(f"{'ok    ' if ok else 'FAILED'} {f:34s} {last}", flush=True)
            if not ok:
                print(text, flush=True)
    try:
        TIMES.parent.mkdir(parents=True, exist_ok=True)
        TIMES.write_text(json.dumps(took, indent=1, sort_keys=True), encoding="utf-8")
    except OSError:
        pass
    print(f"{len(test_files)} test files in {time.time() - start:.0f} s: {'all passed' if good else 'SOMETHING FAILED'}", flush=True)
    return good


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the tests a change can reach.")
    ap.add_argument("files", nargs="*", help="changed files (default: what git says has changed)")
    ap.add_argument("--since", help="also what was committed since this revision (e.g. origin/main)")
    ap.add_argument("--all", action="store_true", help="every test")
    ap.add_argument("--jobs", type=int, default=4, help="test files run at a time (default 4)")
    ap.add_argument("--list", action="store_true", help="only say which test files would run")
    args = ap.parse_args(argv)
    every = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").glob("test_*.py"))
    if args.all:
        chosen = {t: ["--all"] for t in every}
    else:
        files = [f.replace("\\", "/") for f in args.files] or changed(args.since)
        if not files:
            print("nothing has changed since the last commit: no test to run (--all runs every test)")
            return 0
        chosen = choose(files)
        print(f"changed: {', '.join(files)}")
    for t, why in chosen.items():
        print(f"   {t}" + ("" if args.all else f"   <- {', '.join(why[:4])}{' ...' if len(why) > 4 else ''}"))
    left = [t for t in every if t not in chosen]
    print(f"{len(chosen)} of {len(every)} test files" + (f"; not reached by this change: {', '.join(Path(t).stem for t in left)}" if left else ""))
    if args.list or not chosen:
        return 0
    return 0 if run(list(chosen), args.jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
