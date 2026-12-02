"""A broken colorizer must not unregister the other implementation."""

import ast
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest


class NodeRegistrationTests(unittest.TestCase):
    def load_family(self, broken):
        path = Path(__file__).resolve().parents[1] / "vendor/comfyui_custom_nodes/reference-video-colorization/__init__.py"
        tree = ast.parse(path.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "register_node_family")

        def import_module(name, package):
            if name == broken:
                raise ModuleNotFoundError("missing dependency")
            key = "ColorMNetVideo" if name == ".nodes" else "DeepExColorVideoNode"
            return SimpleNamespace(NODE_CLASS_MAPPINGS={key: object()})

        context = {
            "__name__": "test_colorizers",
            "importlib": SimpleNamespace(import_module=import_module),
            "NODE_CLASS_MAPPINGS": {},
            "NODE_DISPLAY_NAME_MAPPINGS": {},
            "NODE_IMPORT_ERRORS": {},
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), context)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            context["register_node_family"]("nodes", "ColorMNet")
            context["register_node_family"]("DeepExemplarColorizationNodes", "Deep Exemplar")
        return context

    def test_deep_exemplar_import_failure_keeps_colormnet(self):
        result = self.load_family(".DeepExemplarColorizationNodes")
        self.assertIn("ColorMNetVideo", result["NODE_CLASS_MAPPINGS"])
        self.assertEqual(result["NODE_DISPLAY_NAME_MAPPINGS"]["ColorMNetVideo"], "ColorMNetVideo")
        self.assertIn("Deep Exemplar", result["NODE_IMPORT_ERRORS"])

    def test_colormnet_import_failure_keeps_deep_exemplar(self):
        result = self.load_family(".nodes")
        self.assertIn("DeepExColorVideoNode", result["NODE_CLASS_MAPPINGS"])
        self.assertIn("ColorMNet", result["NODE_IMPORT_ERRORS"])

    def test_both_implementations_register(self):
        result = self.load_family(None)
        self.assertEqual(set(result["NODE_CLASS_MAPPINGS"]), {"ColorMNetVideo", "DeepExColorVideoNode"})
        self.assertFalse(result["NODE_IMPORT_ERRORS"])
