from pathlib import Path
import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


ROOT = Path(__file__).resolve().parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def extra_compile_args():
    if sys.platform.startswith("win"):
        return ["/O2", "/EHsc", "/std:c++17"]
    return ["-O3", "-DNDEBUG", "-std=c++17"]


ext_modules = [
    Pybind11Extension(
        "fast_nms_cpp",
        sorted(
            [
                "bindings/pybind_module.cpp",
                "src/nms.cpp",
            ]
        ),
        include_dirs=[
            str((ROOT / "include").resolve()),
            str((ROOT / "third_party" / "eigen-3.4.0").resolve()),
        ],
        cxx_std=17,
        extra_compile_args=extra_compile_args(),
    ),
]


setup(
    name="fast_nms_cpp",
    version="0.2.0",
    description="High-performance YOLO NMS kernels with pybind11 bindings.",
    long_description=README,
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
