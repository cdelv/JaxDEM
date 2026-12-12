# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
"""Run each Python block of README.md, in order, in one namespace.

README.md takes three parts from the scripts in this folder: the Bridge law
(sandcastle.py), the Bond law (granite.py) and the geometry of one drum
(sweep.py). This check supplies each part before the block that uses it.
"""

import os
import re
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
readme = HERE.parent / "README.md"
blocks = re.findall(r"```python\n(.*?)```", readme.read_text(), flags=re.S)
assert blocks, "README.md has no Python blocks"


def law(script: str, decorator: str, name: str) -> str:
    """The source of one force law class of a script."""
    pattern = rf"@jax\.tree_util\.register_dataclass\n@{decorator}\(slots=True\)\nclass {name}.*?\n\n\n"
    return re.search(pattern, (HERE / script).read_text(), flags=re.S).group(0)


# The drum of sweep.py, with the names of the README block.
DRUM = """
R, DEPTH, G = 20.0, 7.84, 10.0  # radius and length of a drum, gravity. A grain radius is about 0.5.
grid = jnp.meshgrid(jnp.arange(-R, R, 1.12), jnp.arange(0.56, DEPTH, 1.12), jnp.arange(-R, 0, 1.12))
bed = jnp.stack(grid, -1).reshape(-1, 3)
bed = bed[jnp.hypot(bed[:, 0], bed[:, 2]) < R - 1.7]  # the grains: the lower half of the drum
angle, along = jnp.meshgrid(jnp.linspace(0, 2 * jnp.pi, 157, endpoint=False), (jnp.arange(10) + 0.5) * DEPTH / 10)
wall = jnp.stack([R * jnp.cos(angle), along, R * jnp.sin(angle)], -1).reshape(-1, 3)  # a ring of spheres
center = jnp.array([0.0, DEPTH / 2, 0.0])
box = jnp.array([2 * R + 6, DEPTH, 2 * R + 6])  # periodic along the axis of the drum
sand = jdem.MaterialTable.from_materials(
    [jdem.Material.create("elasticfrict", young=2e4, poisson=0.3, density=1.0, mu=0.5, e=0.3, mu_r=0.05)],
    matcher=jdem.MaterialMatchmaker.create("harmonic"),
)
"""
# The text in a block that needs a part, and the part.
PARTS = {
    "Bridge(": law("sandcastle.py", "dataclass", "Bridge"),
    "Bond(": law("granite.py", r"dataclasses\.dataclass", "Bond"),
    "def drum(": DRUM,
}
namespace: dict = {}
exec("import dataclasses\nfrom dataclasses import dataclass\nimport jax\nimport jax.numpy as jnp\nimport jaxdem as jdem\n", namespace)
with tempfile.TemporaryDirectory() as scratch:
    os.chdir(scratch)  # the quick start writes VTK files
    for number, block in enumerate(blocks, 1):
        for mark, part in PARTS.items():
            if mark in block:
                exec(part, namespace)
        exec(compile(block, f"README.md block {number}", "exec"), namespace)
        print(f"block {number} of {len(blocks)}: ok")
assert namespace["above"].shape == (16,)
