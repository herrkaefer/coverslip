"""Vertical ML application packages registered into the shared Coverslip platform.

Each subdirectory under `apps/` owns its own data loaders, PyTorch models, training loop,
and post-processing, and exposes a `BaseModelPlugin` to register into `core.ModelRegistry`.
"""
