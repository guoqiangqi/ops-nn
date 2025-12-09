import os
import sys
import subprocess
from pathlib import Path
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=""):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)


class CMakeBuild(build_ext):
    def build_extension(self, ext):
        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        
        if not os.path.exists(extdir):
            os.makedirs(extdir)
        
        # 获取 Ascend 路径
        ascend_home = os.environ.get(
            "ASCEND_HOME_PATH", 
            "/home/ma-user/Ascend/ascend-toolkit/latest"
        )
        
        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            f"-DCMAKE_BUILD_TYPE=Release",
            f"-DASCEND_HOME={ascend_home}",
        ]
        
        build_temp = os.path.join(self.build_temp, ext.name)
        if not os.path.exists(build_temp):
            os.makedirs(build_temp)
        
        # 设置环境变量
        env = os.environ.copy()
        custom_op_lib = os.path.join(ascend_home, "opp/vendors/custom_nn/op_api/lib")
        ascend_lib = os.path.join(ascend_home, "lib64")
        
        ld_paths = [custom_op_lib, ascend_lib]
        if "LD_LIBRARY_PATH" in env:
            ld_paths.append(env["LD_LIBRARY_PATH"])
        env["LD_LIBRARY_PATH"] = ":".join(ld_paths)
        
        # 打印调试信息
        print(f"Building with ASCEND_HOME={ascend_home}")
        print(f"LD_LIBRARY_PATH={env['LD_LIBRARY_PATH']}")
        
        # 运行 CMake 配置
        subprocess.check_call(
            ["cmake", ext.sourcedir] + cmake_args, 
            cwd=build_temp, 
            env=env
        )
        
        # 运行 CMake 构建
        subprocess.check_call(
            ["cmake", "--build", ".", "-j4", "--verbose"], 
            cwd=build_temp, 
            env=env
        )


def get_version():
    """读取版本号"""
    return "1.0.0"


setup(
    name="optimized_transducer_ascend_ops",
    version=get_version(),
    author="Your Name",
    author_email="your.email@example.com",
    description="Optimized Transducer RNN-T Loss for Ascend NPU",
    long_description=Path("README.md").read_text() if Path("README.md").exists() else "",
    long_description_content_type="text/markdown",
    ext_modules=[CMakeExtension("optimized_transducer_ascend_ops")],
    cmdclass={"build_ext": CMakeBuild},
    python_requires=">=3.7",
    install_requires=[
        "torch>=1.11.0",
    ],
    zip_safe=False,
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3",
        "Programming Language :: C++",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)