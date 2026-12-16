"""Check CLI routing without requiring a GPU, dataset or compiled extension."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import inference
from basicsr.utils.options import parse_options

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'options/test/001_IET_SRx2_scratch.yml'


class TestDeviceSelection(unittest.TestCase):
    def parse_test(self, *args):
        with patch.object(sys, 'argv', ['basicsr/test.py', '-opt', str(CONFIG), *args]):
            return parse_options(str(ROOT), is_train=False)

    def parse_inference(self, *args):
        with patch.object(sys, 'argv', ['inference.py', *args]):
            return inference.get_parser()

    def test_test_default_respects_yaml_and_overrides(self):
        opt, _ = self.parse_test()
        self.assertEqual(opt['num_gpu'], 1)
        self.assertEqual(Path(opt['path']['results_root']), ROOT / 'results' / opt['name'])
        opt, _ = self.parse_test('--force_yml', 'num_gpu=2')
        self.assertEqual(opt['num_gpu'], 2)

    def test_explicit_cpu(self):
        with patch('torch.cuda.is_available', side_effect=AssertionError('unexpected GPU probe')):
            opts, args = self.parse_test('--device', 'cpu', '--cpu-threads', '8', '--force_yml', 'num_gpu=1')
            result = self.parse_inference('--device', 'cpu', '--cpu-threads', '8')
        self.assertEqual(opts['num_gpu'], 0)
        self.assertEqual(Path(opts['path']['results_root']), ROOT / 'results/cpu' / opts['name'])
        self.assertEqual(args.cpu_threads, 8)
        self.assertEqual((result.device, result.cpu_threads, result.out_path), ('cpu', 8, 'results/cpu/inference/'))

    def test_auto_device(self):
        for available, device in [(True, 'cuda'), (False, 'cpu')]:
            with patch('torch.cuda.is_available', return_value=available):
                opts, _ = self.parse_test('--device', 'auto')
                self.assertEqual(opts['num_gpu'], int(available))
                args = self.parse_inference()
                self.assertEqual(args.device, device)
                if available:
                    self.assertEqual(args.out_path, 'results/test/')

    def test_explicit_output_directory(self):
        args = self.parse_inference('--device', 'cpu', '-o', 'custom')
        self.assertEqual(args.out_path, 'custom')


if __name__ == '__main__':
    unittest.main()
