"""Builds the optional C++ solver.

Declared optional: if the toolchain cannot build it (no compiler, or one without
C++26), setuptools warns and carries on, and composition_strategy_factory falls
back to the pure-Python solver.
"""

from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "perfect_blackjack._cdsolver",
            sources=["src/perfect_blackjack/_cdsolver.cpp"],
            extra_compile_args=["-O3", "-std=c++26"],
            optional=True,
        ),
    ],
)
