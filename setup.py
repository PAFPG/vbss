"""Setup with an optional native extension.

The _mfm_accel extension is generated from its .pyx source when Cython is available,
otherwise it is compiled from the checked-in C source. If compilation fails,
the package still installs — the Python fallback is used at runtime.
"""

import sys
from distutils.errors import CCompilerError, DistutilsExecError, DistutilsPlatformError

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

_mfm_build_error_types = (CCompilerError, DistutilsExecError, DistutilsPlatformError)


def _mfm_compile_args(compiler_type: str) -> list[str]:
    if compiler_type == "msvc":
        return ["/O2"]
    if compiler_type in {"cygwin", "mingw32", "unix"}:
        return ["-O2"]
    return []


class _MfmBuildExt(build_ext):
    def build_extensions(self) -> None:
        compile_args = _mfm_compile_args(self.compiler.compiler_type)
        for extension in self.extensions:
            if extension.name == "vbsdecode._mfm_accel":
                extension.extra_compile_args = compile_args
        try:
            super().build_extensions()
        except _mfm_build_error_types as exc:
            self.extensions = []
            self.distribution.ext_modules = []
            wheel_command = self.distribution.command_obj.get("bdist_wheel")
            if wheel_command is not None:
                wheel_command.root_is_pure = True
            print(
                f"\nWARNING: Native MFM decoder was not built: {exc}\n"
                "Installing without native MFM decoder (Python fallback will be used).\n",
                file=sys.stderr,
            )


def _mfm_extension(source: str) -> Extension:
    return Extension(
        "vbsdecode._mfm_accel",
        sources=[source],
    )


try:
    from Cython.Build import cythonize

    ext_modules = cythonize(
        [_mfm_extension("src/vbsdecode/_mfm_accel.pyx")],
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
        },
    )
except ImportError:
    ext_modules = [_mfm_extension("src/vbsdecode/_mfm_accel.c")]
    print("Cython not found — building _mfm_accel from generated C", file=sys.stderr)


def run_setup():
    setup(ext_modules=ext_modules, cmdclass={"build_ext": _MfmBuildExt})


run_setup()
