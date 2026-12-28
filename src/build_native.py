"""Build and exercise the Windows CPython extension without changing system PATH."""
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

HERE = Path(__file__).resolve().parent


def build():
    import numpy as np
    import pybind11
    os.chdir(HERE)
    toolchain = Path(os.environ["MINGW_BIN"])
    default_eigen = Path(sys.prefix) / "Lib/site-packages/casadi/include/eigen3"
    eigen = Path(os.environ.get("EIGEN3_INCLUDE_DIR", default_eigen))
    if not (eigen / "Eigen/Core").is_file():
        raise SystemExit("Set EIGEN3_INCLUDE_DIR to the folder containing Eigen/Core.")
    if not (toolchain / "g++.exe").is_file():
        raise SystemExit("Set MINGW_BIN to the w64devkit bin folder.")
    py_lib = Path(sys.base_prefix) / "libs" / f"python{sys.version_info.major}{sys.version_info.minor}.lib"
    ext = "gate_state" + sysconfig.get_config_var("EXT_SUFFIX")
    cmd = [str(toolchain / "g++.exe"), "-std=c++17", "-O2", "-shared", "-static",
           # This extension statically links its own MinGW runtime. Keep its
           # pybind11 registry separate from the one in SciPy's binary wheels.
           '-DPYBIND11_COMPILER_TYPE="_phase2_mingw_static"',
           "-I" + os.path.relpath(pybind11.get_include()), "-I" + str(eigen),
           "-I" + sysconfig.get_path("include"), "-I" + os.path.relpath(np.get_include()),
           "cpp/gate_state.cpp", str(py_lib), "-o", ext]
    env = dict(os.environ, PATH=str(toolchain.resolve()) + os.pathsep + os.environ["PATH"])
    subprocess.run(cmd, env=env, check=True)
    import gate_state
    after = gate_state.predict_cv(np.array([-.50, 1.0]), .040)
    np.testing.assert_allclose(after, [-.46, 1.])
    print(ext, "Eigen", gate_state.eigen_version, "40 ms prediction:", after)


if __name__ == "__main__":
    build()
