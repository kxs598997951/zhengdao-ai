import re
import unittest

from zhengdao import __version__, versioned_html


class VersionTests(unittest.TestCase):
    def test_version_format(self):
        self.assertIsNotNone(re.fullmatch(r"\d+\.\d+\.\d+(?:-dev\.\d+)?", __version__))

    def test_html_version(self):
        raw = '<title>正道的光 AI V__ZHENGDAO_VERSION__</title><span>V__ZHENGDAO_VERSION__</span>'.encode()
        expected = f'<title>正道的光 AI V{__version__}</title><span>V{__version__}</span>'.encode()
        self.assertEqual(versioned_html(raw), expected)
        self.assertEqual(versioned_html(b'unchanged'), b'unchanged')
