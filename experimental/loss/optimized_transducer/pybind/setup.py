import os, subprocess
from pathlib import Path
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext

class CMakeExt(Extension):
    def __init__(self, name):
        super().__init__(name, sources=[])
        self.sourcedir = os.path.abspath(".")

class CMakeBuild(build_ext):
    def run(self):
        for ext in self.extensions:
            outdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
            build_dir = Path(self.build_temp) / ext.name
            build_dir.mkdir(parents=True, exist_ok=True)
            subprocess.check_call(["cmake", ext.sourcedir, f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={outdir}"], cwd=build_dir)
            subprocess.check_call(["cmake", "--build", ".", "-j4"], cwd=build_dir)

setup(
    name="optimized_transducer_ascend_ops",
    version="0.0.1",
    ext_modules=[CMakeExt("optimized_transducer_ascend_ops")],
    cmdclass={"build_ext": CMakeBuild},
    install_requires=["torch"],
)
