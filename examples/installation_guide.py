# SPDX-License-Identifier: BSD-3-Clause
# Part of the JaxDEM project - https://github.com/cdelv/JaxDEM
r"""Installation and Setup
--------------------------

Install JaxDEM from PyPI, GitHub, or a local checkout. Python 3.12+ and
JAX 0.9.1+ are required. The core install includes dynamics, analysis, and
energy minimization; optional extras add:

* ``[io]`` — VTK, HDF5, and Orbax checkpointing
* ``[rl]`` — reinforcement-learning environments, models, and trainers
* ``[all]`` — all runtime optional features (``io`` and ``rl``)
* ``[docs]`` — Sphinx documentation build tools
* ``[test]`` — test suite and type-checking dependencies
* ``[dev]`` — all runtime, documentation, and test dependencies combined

Select hardware support (CPU, CUDA, TPU) through JAX's own extras.
"""

# %%
# Create a Virtual Environment
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# .. code-block:: bash
#
#    python -m venv .venv
#    source .venv/bin/activate
#    python -m pip install --upgrade pip
#
# On Windows PowerShell, activate with ``.\.venv\Scripts\Activate.ps1``.

# %%
# Install from PyPI
# ~~~~~~~~~~~~~~~~~
# Core simulation tools (CPU backend):
#
# .. code-block:: bash
#
#    python -m pip install JaxDEM
#
# Add the ``[io]`` extra for VTK/HDF5 exports and simulation checkpoints:
#
# .. code-block:: bash
#
#    python -m pip install "JaxDEM[io]"
#
# Install all runtime extras (``io`` and ``rl``) together with JAX's CUDA 13
# backend (use ``jax[cuda12]`` for CUDA 12 or ``jax[tpu]`` on a TPU VM):
#
# .. code-block:: bash
#
#    python -m pip install "JaxDEM[all]" "jax[cuda13]"
#
# See the `JAX installation guide
# <https://docs.jax.dev/en/latest/installation.html>`_ for platform and driver
# requirements.

# %%
# Install from GitHub
# ~~~~~~~~~~~~~~~~~~~
# To install the latest development commit directly from GitHub:
#
# .. code-block:: bash
#
#    python -m pip install "JaxDEM @ git+https://github.com/cdelv/JaxDEM.git"
#    python -m pip install "JaxDEM[io] @ git+https://github.com/cdelv/JaxDEM.git"
#    python -m pip install "JaxDEM[all] @ git+https://github.com/cdelv/JaxDEM.git" "jax[cuda13]"

# %%
# Install a Local Checkout
# ~~~~~~~~~~~~~~~~~~~~~~~~
#
# .. code-block:: bash
#
#    git clone https://github.com/cdelv/JaxDEM.git
#    cd JaxDEM
#    python -m pip install -e ".[io]"
#
# Combine extras and a JAX backend as needed:
#
# .. code-block:: bash
#
#    python -m pip install -e ".[all]" "jax[cuda13]"
#    python -m pip install -e ".[dev]" "jax[cuda13]"
#
# Verify the installation and active JAX backend:
#
# .. code-block:: bash
#
#    python -c "import jax, jaxdem; print(jaxdem.__version__, jax.__version__, jax.devices())"

# %%
# GPU Acceleration with Pallas
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# On a CUDA GPU, JaxDEM runs these parts of a step as GPU kernels written with
# Mosaic GPU, the GPU backend of JAX Pallas:
#
# * the pair forces of the cell lists and of the neighbor lists,
# * the build of the neighbor list,
# * the remap of the contact history after a rebuild.
#
# You need JAX with CUDA and nothing more, and you do not change your code.
# JaxDEM compiles each kernel from the JAX code of your force law and of your
# domain when ``jax.jit`` traces the step, so a custom force law or a custom
# domain gets a kernel too. The kernels work under ``jax.vmap``.
#
# The pure JAX implementation runs instead, with results that agree to rounding:
#
# * on CPU, TPU, ROCm and Metal backends,
# * for the derivative passes of automatic differentiation, and under
#   ``shard_map`` sharding,
# * for a force law or a domain with an operation that has no kernel form, for
#   example ``jnp.sort``, ``jnp.cumsum``, ``jnp.searchsorted``, ``jnp.interp``,
#   ``float16`` or complex numbers, or an array of more than 64 values for one
#   particle (to index a large table is fine).
#
# JaxDEM does not warn in the last case. To see whether your force law has a
# kernel, compare the time of a step with the kernels on and off.
#
# To turn the kernels off, set the environment variable
# ``JAXDEM_DISABLE_PALLAS=1`` before you start Python, or do it at run time:
#
# .. code-block:: python
#
#    import jaxdem as jdem
#
#    jdem.set_pallas_enabled(False)  # force pure JAX (re-enable with True or None)
#
#    with jdem.pallas_enabled(False):
#        ...  # run pure JAX inside this block only
#
# .. note::
#
#    Mosaic GPU is an experimental part of JAX. After you upgrade JAX, check that
#    ``jaxdem.is_pallas_enabled()`` is still ``True`` on your GPU and that no
#    ``No GPU kernel for ...`` warning appears.
#
# %%
# Next Steps
# ~~~~~~~~~~
#
# - :doc:`Introduction <../auto_examples/introduction>`
# - :doc:`State Guide <../auto_examples/state_guide>`
# - :doc:`System Guide <../auto_examples/system_guide>`
# - :doc:`Materials Guide <../auto_examples/materials_guide>`
