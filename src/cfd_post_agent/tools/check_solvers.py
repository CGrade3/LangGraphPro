"""
Detect CFD solver type by matching folder structure against solver_detection.yml.
"""
from pathlib import Path


def _load_rules() -> list:
    try:
        import yaml
    except ImportError:
        raise ImportError("pyyaml is required: pip install pyyaml")
    data = (Path(__file__).resolve().with_name("solver_detection.yml")
            .read_text(encoding="utf-8"))
    return yaml.safe_load(data)["solvers"]


def _score(root: Path, solver: dict) -> int:
    req = solver.get("required", {})

    # Required dirs
    for d in req.get("dirs", []):
        if not (root / d).is_dir():
            return 0

    # Required files
    for f in req.get("files", []):
        if not (root / f).is_file():
            return 0

    # Required any_glob (at least one must match)
    any_globs = req.get("any_glob", [])
    if any_globs and not any(list(root.glob(g)) for g in any_globs):
        return 0

    # Base score for passing required checks
    score = 10

    opt = solver.get("optional", {})

    for item in opt.get("dirs", []):
        if (root / item["path"]).is_dir():
            score += item["score"]

    for item in opt.get("files", []):
        if (root / item["path"]).is_file():
            score += item["score"]

    for item in opt.get("globs", []):
        if list(root.glob(item["pattern"])):
            score += item["score"]

    return score


def _detect_in(root: Path, rules: list) -> tuple[str, int]:
    """Return (solver_name, score) for a single directory."""
    best_name, best_score = "Unknown", 0
    for solver in rules:
        s = _score(root, solver)
        if s > best_score:
            best_score, best_name = s, solver["name"]
    return best_name, best_score


def detect_solver(dir_path: str, max_depth: int = 3) -> str:
    """
    Detect CFD solver type by searching dir_path and its subdirectories.
    Walks up to max_depth levels deep and returns the first confident match.

    Returns one of: "OpenFOAM", "Fluent", "PiFlow", "Unknown"
    """
    root = Path(dir_path)
    if not root.is_dir():
        return "Unknown"

    rules = _load_rules()

    # BFS across subdirectories up to max_depth
    queue: list[tuple[Path, int]] = [(root, 0)]
    while queue:
        current, depth = queue.pop(0)
        name, score = _detect_in(current, rules)
        if score > 0:
            return name
        if depth < max_depth:
            try:
                subdirs = [d for d in current.iterdir() if d.is_dir()]
            except PermissionError:
                continue
            queue.extend((d, depth + 1) for d in sorted(subdirs))

    return "Unknown"


if __name__ == "__main__":
    res = detect_solver(r'C:\Users\13054\Desktop\piflow1')
    print(res)
