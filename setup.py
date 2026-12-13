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
            # -ffp-contract=off: no fused multiply-add, so every a*b+c rounds twice
            # exactly as Python does. That is what makes the EVs bit-identical.
            extra_compile_args=["-O3", "-std=c++26", "-ffp-contract=off"],
            optional=True,
        ),
    ],
)
