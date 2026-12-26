"""Documentation ownership and local-link release checks."""

from __future__ import annotations

import ast
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ROOT_GUIDES = (ROOT / "README.md", ROOT / "MANUAL.md", ROOT / "TODO.md")
DOCUMENTATION_AREAS = (
    "getting_started",
    "reference",
    "development",
    "backends",
    "algorithms",
    "research",
    "releases",
    "campaigns",
    "lessons",
)
ALGORITHM_CONTENTS = {
    "assembly": {
        "README.md",
        "h200_sm90",
        "rtx_pro_5000_sm120",
        "quadro_rtx6000_sm75",
    },
    "advection_diffusion_reaction": {
        "README.md",
        "assembly.tex",
    },
    "advection_reaction": {
        "README.md",
        "upwind_block_gauss_seidel.tex",
        "upwind_scc_ordering.tex",
    },
    "diffusion_reaction": {
        "README.md",
        "assembly.tex",
        "postprocessing.tex",
    },
    "hp_amg": {
        "README.md",
        "hp_amg.tex",
        "hierarchies.md",
    },
    "quadrature": {
        "README.md",
        "symmetric_triangle_quadrature.tex",
    },
}
DEVELOPMENT_PLAN_CONTENTS = {
    "cache_reuse_policy.md",
    "README.md",
    "face_block_hp_multigrid.md",
    "diffusion_stabilization_global_scales.md",
    "unrelated_mesh_transfer.md",
    "unsteady_solver_validation.md",
    "raw_cuda_adr_tensor.md",
    "package_reorganization.md",
    "shipped_kernel_choices.md",
    "curvilinear_elements.md",
}
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
DOCUMENTED_REPOSITORY_PATH = re.compile(
    r"`((?:configs|scripts|campaigns)/[^`\s*?\[\]<>]+\.(?:json|py|sh))`"
)


def _documentation_markdown() -> tuple[Path, ...]:
    # What campaigns write under docs/campaigns/<name>/ stays on the machine that ran
    # them and is not tracked, so only the index of that folder is checked.
    campaigns = DOCS / "campaigns"
    return ROOT_GUIDES + tuple(sorted(
        path for path in DOCS.rglob("*.md")
        if not path.is_relative_to(campaigns) or path.parent == campaigns
    ))


def _local_link_target(source: Path, raw_target: str) -> Path | None:
    target = raw_target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1]

    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc or target.startswith("#"):
        return None

    path_text = unquote(parsed.path)
    if not path_text:
        return None
    if path_text.startswith("/"):
        return ROOT / path_text.lstrip("/")
    return source.parent / path_text


def test_documentation_areas_have_indexes() -> None:
    assert {path.name for path in DOCS.iterdir() if path.is_dir()} == set(
        DOCUMENTATION_AREAS
    )
    for area in DOCUMENTATION_AREAS:
        assert (DOCS / area / "README.md").is_file(), area


def test_algorithm_tree_contains_only_maintained_topics() -> None:
    algorithms = DOCS / "algorithms"
    assert {path.name for path in algorithms.iterdir()} == {
        "README.md",
        *ALGORITHM_CONTENTS,
    }
    for topic, expected in ALGORITHM_CONTENTS.items():
        actual = {path.name for path in (algorithms / topic).iterdir()}
        assert actual == expected, topic


def test_development_plan_tree_is_indexed_and_linked_from_todo() -> None:
    plans = DOCS / "development" / "plans"
    assert {path.name for path in plans.iterdir()} == DEVELOPMENT_PLAN_CONTENTS

    index = (plans / "README.md").read_text(encoding="utf-8")
    todo = (ROOT / "TODO.md").read_text(encoding="utf-8")
    for filename in DEVELOPMENT_PLAN_CONTENTS - {"README.md"}:
        assert f"]({filename})" in index, filename
        assert f"docs/development/plans/{filename}" in todo, filename


def test_generated_pdfs_are_not_tracked_as_documentation() -> None:
    assert not tuple(DOCS.rglob("*.pdf"))


def test_local_markdown_links_resolve() -> None:
    failures: list[str] = []
    for source in _documentation_markdown():
        text = source.read_text(encoding="utf-8")
        for match in MARKDOWN_LINK.finditer(text):
            target = _local_link_target(source, match.group(1))
            if target is None:
                continue
            if not target.resolve().is_relative_to(ROOT):
                failures.append(
                    f"{source.relative_to(ROOT)} -> {match.group(1)!r} (outside this checkout)"
                )
            elif not target.exists():
                failures.append(
                    f"{source.relative_to(ROOT)} -> {match.group(1)!r}"
                )

    assert not failures, "broken local Markdown links:\n" + "\n".join(failures)


TEMPLATE_PLACEHOLDER = re.compile(r"\{\{[A-Z][A-Z0-9_]*\}\}")


def test_documentation_has_no_unfilled_template_placeholders() -> None:
    """Generated or staged text must be filled in before it is published."""
    failures = [
        f"{path.relative_to(ROOT)}: {placeholder}"
        for path in _documentation_markdown()
        for placeholder in TEMPLATE_PLACEHOLDER.findall(path.read_text(encoding="utf-8"))
    ]
    assert not failures, "unfilled placeholders:\n" + "\n".join(failures)


GITHUB_UNSAFE_INLINE_MATH = re.compile(r"\\[,;:!{}\\]|\*")


def test_root_guides_use_github_safe_math() -> None:
    """GitHub applies Markdown escapes inside $...$ and $$...$$ before MathJax.

    `\\,` loses its backslash and `^{*}` turns into emphasis, so display math
    must use fenced ```math blocks, and inline math with such sequences must
    use the $`...`$ form, both of which reach MathJax verbatim.
    """
    failures = []
    for path in ROOT_GUIDES[:2]:
        prose = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
        prose = re.sub(r"\$`.*?`\$|`[^`\n]*`", "", prose)
        if "$$" in prose:
            failures.append(f"{path.name}: $$ display math")
        for formula in re.findall(r"(?<![\\$])\$([^$\n]+?)\$", prose):
            if GITHUB_UNSAFE_INLINE_MATH.search(formula):
                failures.append(f"{path.name}: inline ${formula}$")
    assert not failures, "math GitHub would mangle:\n" + "\n".join(failures)


def test_documented_script_and_config_paths_resolve() -> None:
    failures: list[str] = []
    for source in _documentation_markdown():
        text = source.read_text(encoding="utf-8")
        for match in DOCUMENTED_REPOSITORY_PATH.finditer(text):
            raw_path = match.group(1)
            if not (ROOT / raw_path).is_file():
                failures.append(f"{source.relative_to(ROOT)} -> {raw_path}")

    assert not failures, "missing documented scripts/configs:\n" + "\n".join(failures)


def test_advection_boundary_contract_covers_public_modes() -> None:
    contract = (DOCS / "reference" / "advection_boundary_stabilization.md").read_text(
        encoding="utf-8"
    )
    manual = (ROOT / "MANUAL.md").read_text(encoding="utf-8")
    for mode in ("penalty", "eliminate", "zero-flux"):
        assert f"| `{mode}` |" in contract, mode
    assert "supports three boundary modes" in manual
    assert "advection_stabilization=None" in contract
    assert "| CuPy | `penalty`, `eliminate` | Same forms as NumPy |" in contract
    assert "face-basis reference tables" in contract
    assert "CuPy stabilization is rejected" not in manual
    assert "NumPy and CuPy accept" in manual



def test_hybridge_functions_have_docstrings() -> None:
    """Require a short description on every package function and method."""
    missing: list[str] = []
    for source in sorted((ROOT / "hybridge").rglob("*.py")):
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if ast.get_docstring(node, clean=False):
                continue
            missing.append(
                f"{source.relative_to(ROOT)}:{node.lineno} ({node.name})"
            )

    assert not missing, "functions without docstrings:\n" + "\n".join(missing)
