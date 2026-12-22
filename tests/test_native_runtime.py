import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from zhengdao.native_runtime import release_preview, poll_status, scroll_page


class RuntimeTest(unittest.TestCase):
    def test_release_and_poll(self):
        desktop = SimpleNamespace(studio=SimpleNamespace(personal=Mock()), ticket='pending')
        release_preview(desktop)
        desktop.studio.personal.forget.assert_called_once_with()
        self.assertIsNone(desktop.ticket)
        actions = SimpleNamespace(jobs=Mock(), evaluations=Mock())
        poll_status(actions)
        actions.jobs.status.assert_called_once_with(verify=False)
        actions.evaluations.status.assert_called_once_with()

    def test_real_tk_scroll(self):
        import tkinter as tk
        from tkinter import ttk
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        try:
            root.geometry('420x240')
            page = scroll_page(root)
            for i in range(40):
                ttk.Label(page, text=str(i)).pack()
            root.update()
            canvas = page.master
            self.assertGreater(canvas.bbox('all')[3], canvas.winfo_height())
            canvas.yview_moveto(1)
            root.update()
            self.assertGreater(canvas.yview()[0], 0)
        finally:
            root.destroy()
