import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {"pymunk": ("src/sim/",), "pygame": ("src/video/",), "imageio_ffmpeg": ("src/video/",)}
PURE = ("src/ga/", "src/controller/", "src/body/", "src/walls/", "src/scoring/")  # the functional core
CORE_FORBIDDEN = {"pymunk", "pygame", "imageio_ffmpeg", "yaml"}  # the pure core never touches I/O


def imported_roots(source):
    roots = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def violations(path, roots):
    rel = path.relative_to(ROOT).as_posix()
    found = [f"{rel} imports {r}" for r, ok in ALLOWED.items() if r in roots and not rel.startswith(ok)]
    if rel.startswith(PURE):
        found += [f"{rel} imports {r}" for r in sorted(roots & CORE_FORBIDDEN)]
    return sorted(set(found))


class ImportBoundaryTest(unittest.TestCase):
    def test_real_tree_respects_the_boundary(self):
        found = []
        for path in list((ROOT / "src").rglob("*.py")) + list(ROOT.glob("*.py")):
            found += violations(path, imported_roots(path.read_text()))
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
