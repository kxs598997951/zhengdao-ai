"""Native main entry smoke with real Tk and services, no model assets.
The unavailable llama runtime module is replaced; no inference is claimed.
"""
import json
import sys
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch


class NativeStartup(unittest.TestCase):
    def test_no_assets_startup(self):
        runtime = ModuleType('zhengdao.local_engines')
        def unavailable(*args, **kwargs):
            raise AssertionError('No model worker should be created without assets')
        runtime.ManagedVision = unavailable
        with patch.dict(sys.modules, {'zhengdao.local_engines': runtime}):
            from zhengdao import desktop
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                models = base/'models'; models.mkdir()
                data = base/'data'
                (models/'.deployment.json').write_text(json.dumps({'vision':'qwen','sdxl':False,'verified':False}))
                original = desktop.Desktop
                observed = []
                def build(root, studio, actions):
                    app = original(root, studio, actions)
                    observed.append((studio.status()['ready'], actions.center.status()['photos'], hasattr(app,'learning')))
                    root.after(100, app.close)
                    return app
                with patch.object(desktop,'Desktop',side_effect=build), patch.object(sys,'argv',['desktop','--models',str(models),'--personal-dir',str(data)]):
                    desktop.main()
                self.assertEqual(observed, [(False,0,True)])


if __name__ == '__main__':
    unittest.main()
