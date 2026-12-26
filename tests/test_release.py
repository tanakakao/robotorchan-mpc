"""Checkout-level navigation and public API audit."""

import json
import re
import tomllib
from importlib.metadata import distribution
from pathlib import Path

import robotorchan_mpc as mpc

ROOT = Path(__file__).resolve().parents[1]


def test_public_exports():
    assert sorted(mpc.__all__) == sorted(
        "Box Controller HorizonProblem LinearDynamics LinearPlant NonlinearDynamics "
        "PlanResult QuadraticCost SolveStatus input_changes".split()
    )
    for name in mpc.__all__:
        assert getattr(mpc, name).__name__ == name


def test_navigation():
    readme = (ROOT / "README.md").read_text(encoding="utf8")
    for n in range(1, 16):
        for path in (f"docs/phase{n}.md", f"examples/phase{n}.ipynb"):
            assert f"]({path})" in readme


def test_local_links():
    for path in [*ROOT.glob("*.md"), *ROOT.glob("docs*/*.md"), *ROOT.glob("examples/*.ipynb")]:
        content = path.read_text(encoding="utf8")
        if path.suffix == ".ipynb":
            content = "\n".join(
                "".join(c["source"])
                for c in json.loads(content)["cells"]
                if c["cell_type"] == "markdown"
            )
        for link in re.findall(r"\]\(([^)]+)\)", content):
            if link.startswith(("https://", "http://")):
                continue
            name, _, anchor = link.partition("#")
            dest = path.parent / name if name else path
            assert dest.is_file(), (path, link)
            if anchor:
                headings = re.findall(r"^#+ (.+)$", dest.read_text(encoding="utf8"), re.M)
                assert anchor in [h.lower().replace(" ", "-") for h in headings], (path, link)


def test_installed_metadata():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"]
    package = distribution(project["name"])
    assert package.version == project["version"]
    assert package.metadata["License-Expression"] == "BSD-3-Clause"
    assert package.metadata.get_all("License-File") == ["LICENSE"]
    assert package.read_text("licenses/LICENSE") == (ROOT / "LICENSE").read_text(encoding="utf8")
