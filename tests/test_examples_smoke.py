import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_MODULES = [
    "advanced_effects",
    "energy_flow",
    "gaussian_packet",
    "polarization_texture",
    "rcp_lcp_crossing",
    "rcp_lcp_parallel",
    "single_packet",
    "two_plane_waves",
]


def load_module(module_name: str):
    module_path = ROOT / "examples" / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_example_scripts_run_without_errors():
    for module_name in EXAMPLE_MODULES:
        module = load_module(module_name)
        module.run()
