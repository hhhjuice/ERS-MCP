"""Build the vendored maskrcnn_benchmark C++/CUDA extension for this deployment.

The vendored csrc is the upstream SGG-ToolKit source adapted for torch 2.0:
AT_CHECK -> TORCH_CHECK, THC helpers replaced with their ATen/c10 equivalents
and Tensor::data<T>() replaced with data_ptr<T>() (see SOURCE.md). The extension
is built in place so that ``from maskrcnn_benchmark import _C`` resolves inside
this repository checkout; the package itself is not installed into the venv.

Run from the tool root with the CUDA 11.8 toolchain active (scripts/build_engine.py
sets CUDA_HOME and TORCH_CUDA_ARCH_LIST=9.0+PTX):

    .venv/bin/python maskrcnn_benchmark/setup.py build_ext --inplace
"""
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

ROOT = Path(__file__).resolve().parent
SOURCES = [str(ROOT / "csrc" / "vision.cpp")]
SOURCES += sorted(str(path) for path in (ROOT / "csrc" / "cpu").glob("*.cpp"))

if CUDA_HOME is not None:
    SOURCES += sorted(str(path) for path in (ROOT / "csrc" / "cuda").glob("*.cu"))
    EXTENSION = CUDAExtension(
        "maskrcnn_benchmark._C",
        sources=SOURCES,
        include_dirs=[str(ROOT / "csrc")],
        define_macros=[("WITH_CUDA", None)],
        extra_compile_args={
            "cxx": ["-O3"],
            "nvcc": ["-O3", "-D__CUDA_NO_HALF_OPERATORS__", "-D__CUDA_NO_HALF_CONVERSIONS__",
                     "-D__CUDA_NO_HALF2_OPERATORS__"],
        },
    )
else:
    from torch.utils.cpp_extension import CppExtension

    EXTENSION = CppExtension("maskrcnn_benchmark._C", sources=SOURCES)

setup(name="maskrcnn_benchmark", version="0.1.0", packages=[],
      ext_modules=[EXTENSION], cmdclass={"build_ext": BuildExtension})
