from pathlib import Path
import copy
import csv
import json
import tempfile
import unittest
import shutil
import subprocess
import sys

from reparse_mc2_tasks import parse_mc2_task_profile, summarize_mc2_tasks


class TaskParser(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.root = Path(self.temp.name)
        self.host, self.tasks = [], []
        task_id = 0
        for block in range(5):
            for call in range(10):
                base = block * 100000 + call * 5000
                duration = 1000 if call == 0 else 200 + call
                connection = 100 + block * 10 + call
                self.host.extend([
                    {'ph': 'X', 'name': f'mc2_task_call::{block}::{call}', 'ts': base - 10, 'dur': duration + 100},
                    {'ph': 'X', 'name': 'AscendCL@aclmdlRIExecuteAsync', 'ts': base - 3, 'dur': 2,
                     'args': {'connection_id': connection}},
                ])
                def add(kind, stream, start, length, connection_id=None):
                    nonlocal task_id
                    task_id += 1
                    args = {'Task Type': kind, 'Physic Stream Id': stream, 'Task Id': task_id, 'Model Id': 42}
                    if connection_id is not None: args['connection_id'] = connection_id
                    self.tasks.append({'ph': 'X', 'ts': start, 'dur': length, 'args': args})
                add('MODEL_EXECUTE', 0, base, 1, connection)
                add('MIX_AIC', 10, base + 20, duration)
                add('CCU_LAUNCH', 20, base + 18, 10)
                for item in range(8): add('CCU_LAUNCH', 30, base + 40 + item * 10, 3)
                add('CCU_LAUNCH', 30, base + duration + 25, 5)
                add('MODEL_WAIT_COMPLETE', 0, base + duration + 40, 1, connection)
        self.write()

    def tearDown(self):
        self.temp.cleanup()

    def write(self):
        (self.root / 'trace_view.json').write_text(json.dumps(self.host))
        (self.root / 'msprof_1.json').write_text(json.dumps(self.tasks))
        with (self.root / 'task_time_1.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['kernel_type', 'stream_id', 'task_id', 'task_start(us)', 'task_time(us)'])
            for event in self.tasks:
                a = event['args']
                writer.writerow([a['Task Type'], a['Physic Stream Id'], a['Task Id'], event['ts'], event['dur']])

    def test_complete_chain_and_first_call_mean(self):
        report = parse_mc2_task_profile(self.root, 0)
        self.assertEqual(len(report['rows']), 50)
        self.assertEqual(report['rows'][0]['complete_compute_RS_Task_us'], '1012')
        self.assertEqual(report['rows'][0]['producer_MIX_us'], '1000')
        reports = []
        for rank in range(8):
            r = copy.deepcopy(report); r['rank'] = rank
            for row in r['rows']:
                row['rank'] = rank
                row['complete_compute_RS_Task_us'] = str(int(row['complete_compute_RS_Task_us']) + rank)
            reports.append(r)
        result = summarize_mc2_tasks(reports, self.root)
        self.assertEqual(result['primary_complete_compute_RS_Task_us'], '303.5')
        self.assertEqual(result['legacy_diagnostic_NOT_acceptance']['last9_max8_median5_Task_us'], '224')
        with (self.root / 'mc2_task_calls.csv').open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 400)

    def test_missing_CCU_rejected_even_when_JSON_and_CSV_agree(self):
        self.tasks.pop(next(i for i, e in enumerate(self.tasks) if e['args']['Task Type'] == 'CCU_LAUNCH'))
        self.write()
        with self.assertRaisesRegex(RuntimeError, 'incomplete MC2 call'):
            parse_mc2_task_profile(self.root, 0)

    def test_ambiguous_execution_rejected(self):
        self.host.append(copy.deepcopy(self.host[1])); self.write()
        with self.assertRaisesRegex(RuntimeError, 'expected one captured graph execution API'):
            parse_mc2_task_profile(self.root, 0)

    def test_different_CSV_duration_rejected(self):
        p = self.root / 'task_time_1.csv'
        text = p.read_text();p.write_text(text.replace('MIX_AIC,10,2,20,1000', 'MIX_AIC,10,2,20,999'))
        with self.assertRaisesRegex(RuntimeError, 'do not agree'):
            parse_mc2_task_profile(self.root, 0)

    def make_burst(self):
        self.host = []
        self.tasks = [e for e in self.tasks if e['args']['Task Type'] not in ('MODEL_EXECUTE', 'MODEL_WAIT_COMPLETE')]
        for block in range(5):
            base = block * 100000
            connection = 500 + block
            self.host.extend([
                {'ph': 'X', 'name': f'mc2_task_block::{block}', 'ts': base - 10, 'dur': 48000},
                {'ph': 'X', 'name': 'AscendCL@aclmdlRIExecuteAsync', 'ts': base - 3, 'dur': 2,
                 'args': {'connection_id': connection}},
            ])
            for kind, start, task in [('MODEL_EXECUTE', base, 1000 + block), ('MODEL_WAIT_COMPLETE', base + 46000, 2000 + block),
                                      ('MEMCPY_ASYNC', base + 3000, 3000 + block)]:
                self.tasks.append({'ph': 'X', 'ts': start, 'dur': 1,
                                   'args': {'Task Type': kind, 'Physic Stream Id': 0, 'Task Id': task,
                                            'Model Id': 42, 'connection_id': connection}})
        self.write()

    def test_ten_call_graph_mapping(self):
        self.make_burst()
        report = parse_mc2_task_profile(self.root, 0)
        self.assertEqual(report['capture_layout'], 'ten_calls_one_graph')
        self.assertEqual(len(report['rows']), 50)
        self.assertEqual(report['rows'][0]['complete_compute_RS_Task_us'], '1012')
        self.assertEqual(report['rows'][1]['complete_compute_RS_Task_us'], '213')

    def test_ten_call_graph_missing_finish_rejected(self):
        self.make_burst()
        self.tasks.pop(next(i for i, e in enumerate(self.tasks) if e['args']['Task Type'] == 'CCU_LAUNCH'))
        self.write()
        with self.assertRaisesRegex(RuntimeError, 'incomplete ten-call graph'):
            parse_mc2_task_profile(self.root, 0)

    def test_identical_detail_exports_count_once(self):
        folder = self.root / 'second_export'
        folder.mkdir()
        shutil.copyfile(self.root / 'task_time_1.csv', folder / 'task_time_2.csv')
        report = parse_mc2_task_profile(self.root, 0)
        self.assertEqual(len(report['rows']), 50)
        self.assertEqual(len(report['csv_selection']['matching_exports']), 2)
        self.assertEqual(report['rows'][0]['complete_compute_RS_Task_us'], '1012')

    def test_summary_export_does_not_hide_detail(self):
        (self.root / 'task_time_summary.csv').write_text('Task Type,Total Time(us)\nMIX_AIC,1200\n')
        report = parse_mc2_task_profile(self.root, 0)
        self.assertEqual(len(report['rows']), 50)
        self.assertEqual({c['status'] for c in report['csv_selection']['candidates']},
                         {'matches_raw_device_JSON', 'not_detail_schema'})

    def test_different_cohort_cannot_replace_matching_detail(self):
        valid = (self.root / 'task_time_1.csv').read_text()
        (self.root / 'task_time_0.csv').write_text(valid.replace('MIX_AIC,10,2,20,1000', 'MIX_AIC,10,2,20,999'))
        report = parse_mc2_task_profile(self.root, 0)
        self.assertTrue(report['csv_selection']['selected'].endswith('task_time_1.csv'))
        self.assertEqual({c['status'] for c in report['csv_selection']['candidates']},
                         {'matches_raw_device_JSON', 'different_task_cohort'})

    def test_two_wrong_detail_exports_still_rejected(self):
        invalid = (self.root / 'task_time_1.csv').read_text().replace('MIX_AIC,10,2,20,1000', 'MIX_AIC,10,2,20,999')
        (self.root / 'task_time_1.csv').write_text(invalid)
        (self.root / 'task_time_2.csv').write_text(invalid)
        with self.assertRaisesRegex(RuntimeError, 'No task_time CSV matches'):
            parse_mc2_task_profile(self.root, 0)

    def test_ten_call_graph_with_duplicate_detail(self):
        self.make_burst()
        shutil.copyfile(self.root / 'task_time_1.csv', self.root / 'task_time_2.csv')
        report = parse_mc2_task_profile(self.root, 0)
        self.assertEqual(report['capture_layout'], 'ten_calls_one_graph')
        self.assertEqual(len(report['rows']), 50)
        self.assertEqual(len(report['csv_selection']['matching_exports']), 2)

    def test_offline_cli_recovers_eight_rank_duplicate_exports(self):
        run = self.root / 'run'
        run.mkdir()
        for rank in range(8):
            folder = run / f'profile_rank_{rank}'
            folder.mkdir()
            for filename in ('trace_view.json', 'msprof_1.json', 'task_time_1.csv'):
                shutil.copyfile(self.root / filename, folder / filename)
            shutil.copyfile(self.root / 'task_time_1.csv', folder / 'task_time_2.csv')
        output = run / 'analysis'
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('reparse_mc2_tasks.py')),
                                 str(run), '--output-dir', str(output)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        summary = json.loads((output / 'mc2_task_summary.json').read_text())
        self.assertEqual(summary['primary_complete_compute_RS_Task_us'], '296.5')
        self.assertTrue(summary['offline_reparse_only'])
        with (output / 'mc2_task_calls.csv').open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 400)
        self.assertEqual(len(list(run.rglob('task_time*.csv'))), 16)

    def test_offline_cli_missing_rank_has_no_acceptance_summary(self):
        output = self.root / 'bad_analysis'
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('reparse_mc2_tasks.py')),
                                 str(self.root), '--output-dir', str(output)], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((output / 'mc2_task_summary.json').exists())
        diagnostics = json.loads((output / 'reparse_diagnostics.json').read_text())
        self.assertEqual(len(diagnostics['ranks']), 8)


if __name__ == '__main__':
    unittest.main()
