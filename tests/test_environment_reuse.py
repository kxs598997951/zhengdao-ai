"""Regression checks: installed compatible environment must not be downloaded again."""
import hashlib
from importlib import metadata,util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import bootstrap
from dependency_check import Requirement,problems,read_requirements

def load(name,path):
    spec=util.spec_from_file_location(name,ROOT/"scripts"/path)
    mod=util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

probe=load("probe_python","probe-python.py")
assets=load("reuse_assets","prepare-full.py")


class ReuseTests(unittest.TestCase):
    def test_python_312_313_reuse_and_315_reject(self):
        for version in [(3,12,8),(3,13,1)]:
            self.assertIsNone(probe.compatibility("CPython",version,64,"AMD64"))
        self.assertIn("3.15",probe.compatibility("CPython",(3,15,0),64,"AMD64"))
        self.assertIsNotNone(probe.compatibility("CPython",(3,13,1),32,"AMD64"))
        self.assertIsNotNone(probe.compatibility("CPython",(3,13,1),64,"AMD64",True))

    def test_full_requirement_graph_active_only(self):
        distributions={
            "a":SimpleNamespace(version="2.0",requires=["b>=2","optional; extra == 'dev'"]),
            "b":SimpleNamespace(version="1.0",requires=[]),
        }
        def lookup(name):
            if name not in distributions:
                raise metadata.PackageNotFoundError(name)
            return distributions[name]
        self.assertEqual(problems([Requirement("a>=1")],lookup),["b>=2: installed 1.0"])
        distributions["b"].version="2.2"
        self.assertEqual(problems([Requirement("a>=1")],lookup),[])
        self.assertEqual(problems([Requirement("a[dev]>=1")],lookup),['optional; extra == "dev": missing'])

    def test_requirements_include_nested_manifest(self):
        names={r.name.lower() for r in read_requirements(ROOT/"requirements-quality.txt")}
        self.assertTrue({"torch","diffusers","transformers","onnxruntime","numpy","peft"} <= names)

    def test_compatible_installed_deps_no_stamp_no_download(self):
        # A first-run install can have no fingerprint but all dependencies already installed.
        with tempfile.TemporaryDirectory() as d,patch.object(bootstrap,"TOOLS",Path(d)),patch.object(bootstrap,"dependency_problems",return_value=[]),patch.object(bootstrap,"torch_compatible",return_value=True),patch.object(bootstrap,"torch_cuda_build",return_value=True),patch.object(bootstrap,"run") as run,patch.object(bootstrap,"prepare_sam2_runtime"),patch.object(bootstrap,"pip_progress_mode",return_value="raw"):
            bootstrap.install_dependencies("cuda")
            self.assertEqual(run.call_count,2)
            self.assertTrue(all(c.args[0][1]=="-c" for c in run.call_args_list))
            self.assertTrue((Path(d)/"dependencies.json").exists())

    def test_only_missing_non_torch_dependencies_trigger_install(self):
        with patch.object(bootstrap,"dependency_problems",side_effect=[["peft: missing"],["peft: missing"],[]]),patch.object(bootstrap,"torch_compatible",return_value=True),patch.object(bootstrap,"torch_cuda_build",return_value=True),patch.object(bootstrap.sys,"prefix","/project/.venv"),patch.object(bootstrap,"record_dependencies"),patch.object(bootstrap,"run") as run,patch.object(bootstrap,"prepare_sam2_runtime"),patch.object(bootstrap,"pip_progress_mode",return_value="raw"):
            bootstrap.install_dependencies("cuda")
            pip_calls=[c.args[0] for c in run.call_args_list if "-m" in c.args[0]]
            self.assertEqual(len(pip_calls),1)
            self.assertIn("requirements-quality.txt",pip_calls[0])
            self.assertNotIn("torch==2.8.0+cu128",pip_calls[0])
            self.assertNotIn("--force-reinstall",pip_calls[0])

    def test_incompatible_torch_build_only_repaired_if_needed(self):
        with patch.object(bootstrap,"dependency_problems",side_effect=[[],[],[]]),patch.object(bootstrap,"torch_compatible",return_value=True),patch.object(bootstrap,"torch_cuda_build",return_value=False),patch.object(bootstrap.sys,"prefix","/project/.venv"),patch.object(bootstrap.shutil,"disk_usage",return_value=SimpleNamespace(free=100*1024**3)),patch.object(bootstrap,"record_dependencies"),patch.object(bootstrap,"run") as run,patch.object(bootstrap,"prepare_sam2_runtime"),patch.object(bootstrap,"pip_progress_mode",return_value="raw"):
            bootstrap.install_dependencies("cuda")
            pip_calls=[c.args[0] for c in run.call_args_list if "-m" in c.args[0]]
            self.assertEqual(len(pip_calls),1)
            self.assertIn("torch==2.8.0+cu128",pip_calls[0])

    def test_offline_missing_does_not_install(self):
        with patch.object(bootstrap,"dependency_problems",return_value=["peft: missing"]),patch.object(bootstrap,"torch_compatible",return_value=True),patch.object(bootstrap,"run") as run:
            with self.assertRaisesRegex(RuntimeError,"离线"):
                bootstrap.install_dependencies("cpu",offline=True)
            run.assert_not_called()

    def test_existing_runtime_no_archive_reused(self):
        with tempfile.TemporaryDirectory() as d:
            models=Path(d)
            runtime=models/"runtime"
            runtime.mkdir()
            exe=runtime/"llama-server.exe"
            exe.write_bytes(b"existing verified runtime")
            sha=assets.RUNTIMES[("Windows","amd64")][2]
            (runtime/".runtime-archive-sha256").write_text(sha+" "+hashlib.sha256(exe.read_bytes()).hexdigest())
            with patch.object(assets.platform,"system",return_value="Windows"),patch.object(assets.platform,"machine",return_value="AMD64"),patch.object(assets,"download") as download:
                assets.install_runtime(models,offline=True)
                download.assert_not_called()


if __name__=="__main__":
    unittest.main()
