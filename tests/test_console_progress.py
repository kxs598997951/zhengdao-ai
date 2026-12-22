import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from download_progress import ConsoleProgress, display_width
from bootstrap import Tee


class Terminal(io.StringIO):
    def isatty(self):
        return True


class ConsoleTests(unittest.TestCase):
    def test_redraw_and_complete(self):
        terminal, log = Terminal(), io.StringIO()
        tee = Tee(terminal, log)
        for percent in (10, 20, 100):
            tee.write_progress('model-00001-of-00004.safetensors', f'[####----------------] {percent}% 2.38 GiB / 4.57 GiB', '3.96 MiB/s', '00:09:26', percent == 100)
        self.assertEqual(terminal.getvalue().count('\n'), 1)
        self.assertEqual(terminal.getvalue().count('\r'), 3)
        self.assertEqual(log.getvalue().count('\n'), 3)
        self.assertIn('100%', terminal.getvalue())

    def test_retry_starts_new_line(self):
        terminal, log = Terminal(), io.StringIO()
        tee = Tee(terminal, log)
        tee.write_progress('model', '50%', '4 MiB/s', '00:01:00')
        tee.write('retry\n')
        self.assertIn('\nretry\n', terminal.getvalue())
        self.assertNotIn('\r', log.getvalue())

    def test_narrow_terminal(self):
        terminal = Terminal()
        with patch('os.get_terminal_size', return_value=__import__('os').terminal_size((80, 25))):
            ConsoleProgress(terminal).update('很长的模型名称' * 10, '[####----------------] 52.2% 2.38 GiB / 4.57 GiB', '3.96 MiB/s', '00:09:26')
        self.assertLessEqual(display_width(terminal.getvalue().strip('\r')), 79)
        self.assertIn('3.96 MiB/s', terminal.getvalue())
        self.assertIn('52.2%', terminal.getvalue())

    def test_redirected_output_plain(self):
        stream = io.StringIO()
        ConsoleProgress(stream).update('model', '50%', '4 MiB/s', '00:01:00')
        self.assertNotIn('\r', stream.getvalue())
        self.assertTrue(stream.getvalue().endswith('\n'))
