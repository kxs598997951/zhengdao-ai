import unittest
from zhengdao.native_options import edit_options


class OptionsTest(unittest.TestCase):
    def test_edit_and_expand(self):
        self.assertIsNone(edit_options('edit', [''], 2, True)['padding'])
        self.assertEqual(edit_options('expand', ['0','50','0','10'], 0, False),
                         dict(padding=[0,50,0,10],feather=0,match=False))
        for values in (['0']*4, ['-1','2','0','0'], ['1'], ['x']*4):
            with self.assertRaises(ValueError): edit_options('expand', values, 2, True)
        with self.assertRaises(ValueError): edit_options('edit', [], 49, True)
