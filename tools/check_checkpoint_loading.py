#!/usr/bin/env python3
"""Exercise each segmentation loader with a fake model, including refusal paths.

Extract only the processor/model load statements; never import GPU entrypoints.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATHS = ['pipeline/internal/generate_samples.py', 'pipeline/internal/flux_runtime.py',
         'pipeline/tools/build_final_validation_packages.py']


class CheckpointLoading(unittest.TestCase):
    def test_success_and_safety_refusals(self):
        for path in PATHS:
            tree = ast.parse((ROOT / path).read_text())
            # Search every statement so a reintroduced try/except is included.
            function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                            and any(isinstance(n, ast.Name) and n.id == 'SegformerForSemanticSegmentation'
                                    for stmt in node.body for n in ast.walk(stmt)))
            start = next(i for i, stmt in enumerate(function.body)
                         if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'processor'
                                                                 for t in stmt.targets))
            end = next(i for i, stmt in enumerate(function.body[start + 1:], start + 1)
                       if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'model'
                                                               for t in stmt.targets)
                       and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Attribute)
                       and stmt.value.func.attr == 'eval')
            code = compile(ast.Module(body=function.body[start:end], type_ignores=[]), path, 'exec')
            for error in [None, ValueError('checkpoint refused'), OSError('checkpoint missing')]:
                with self.subTest(path=path, error=repr(error)):
                    calls = []
                    model = object()
                    def load(*args, **kwargs):
                        calls.append((args, kwargs))
                        if error:
                            raise error
                        return model
                    namespace = dict(SEGFORMER_NAME='local-fixture', torch=SimpleNamespace(float16='fp16'),
                                     SegformerImageProcessor=SimpleNamespace(from_pretrained=lambda name: 'processor'),
                                     SegformerForSemanticSegmentation=SimpleNamespace(from_pretrained=load))
                    if error:
                        with self.assertRaises(type(error)) as caught:
                            exec(code, namespace)
                        self.assertIs(caught.exception, error)
                    else:
                        exec(code, namespace)
                        self.assertIs(namespace['model'], model)
                    self.assertEqual(calls, [(('local-fixture',), {'torch_dtype': 'fp16'})])


if __name__ == '__main__':
    unittest.main()
