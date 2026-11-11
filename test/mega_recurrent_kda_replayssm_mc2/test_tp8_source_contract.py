"""CPU-only source/shape checks; no imports of Torch, DSL or device modules."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / 'samples'


def tree(name):
    return ast.parse((SAMPLES / name / (name + '.py')).read_text(encoding='utf-8'))


class TP8SourceContract(unittest.TestCase):
    def test_recurrence_matches_current_pure(self):
        def recurrence(module):
            cls = next(n for n in module.body if isinstance(n, ast.ClassDef)
                       and n.name == 'RecurrentKDAStage')
            return {n.name: ast.dump(n) for n in cls.body
                    if isinstance(n, ast.FunctionDef)
                    and n.name in ('compute_delta', 'update_state')}
        self.assertEqual(recurrence(tree('mega_recurrent_kda_replayssm')),
                         recurrence(tree('mega_recurrent_kda_replayssm_mc2')))

    def test_runtime_has_no_scheduler_dependency(self):
        source = (SAMPLES / 'mega_recurrent_kda_replayssm_mc2/mega_recurrent_kda_replayssm_mc2.py').read_text()
        self.assertNotIn('qrun-next', source)
        self.assertNotIn('_require_reservation', source)

    def test_supported_shapes_and_complete_rs_bytes(self):
        module = tree('mega_recurrent_kda_replayssm_mc2')
        function = next(n for n in module.body if isinstance(n, ast.FunctionDef)
                        and n.name == 'select_plan')
        namespace = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<select_plan>', 'exec'), namespace)
        select = namespace['select_plan']
        for batch in (8,):
            plan = select(8, batch)
            self.assertEqual(plan['batch'], 8 * batch)
            self.assertEqual(plan['chunks'], batch)
            self.assertEqual(plan['full_RS_input_bytes'], 8 * batch * 8 * 7168 * 2)
            self.assertEqual(plan['full_RS_output_bytes'], batch * 8 * 7168 * 2)
            self.assertFalse(plan['current_revision_hardware_validated'])
        for tp, batch in ((4, 4), (16, 4), (8, 1), (8, 4), (8, 16), (True, 4), (8, True)):
            with self.assertRaises(ValueError):
                select(tp, batch)


if __name__ == '__main__':
    unittest.main()
