============
Installation
============

Using the library
-----------------

Install `uv <https://docs.astral.sh/uv/getting-started/installation/>`_,
then create and activate a local environment:

.. code-block:: bash

   uv venv .venv
   source .venv/bin/activate
   uv pip install --python .venv/bin/python kalmankit

Developer installation
----------------------

Clone the repository and install all optional dependencies from its lockfile:

.. code-block:: bash

   git clone https://github.com/Xylambda/kalmankit.git
   cd kalmankit
   uv sync --all-extras --locked --python 3.12
   source .venv/bin/activate

Development checks require Python 3.11 or newer because unref requires it.
Run commands from the repository root. ``uv run --no-sync`` selects the local
``.venv`` even when the shell is not activated. Activate it in each new shell
when running Python directly. After pulling dependency changes, run
``uv sync --all-extras --locked`` again.

For a narrower environment, select the extra you need instead of all extras:

.. code-block:: bash

   uv sync --locked --extra test
   uv sync --locked --extra docs
   uv sync --locked --extra examples
   uv sync --locked --extra benchmark

Each sync replaces the selected optional dependencies. Use ``--all-extras``
when working across tests, documentation, examples, and benchmarks.

Running checks
--------------

.. code-block:: bash

   uv run --no-sync python -m pytest -v tests
   uv run --no-sync black -l 79 src
   uv run --no-sync ruff check src tests examples
   uv run --no-sync unref check
   uv run --no-sync sphinx-build -W -b html docs/source docs/build/html

See :doc:`benchmarks` for the shared filtering workload and its measurements.
