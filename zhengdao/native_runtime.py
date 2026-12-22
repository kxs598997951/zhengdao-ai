"""Small native UI resource helpers; no model imports."""
import gc


def release_preview(desktop):
    desktop.studio.personal.forget()
    desktop.ticket = None
    gc.collect()


def poll_status(actions):
    return (actions.jobs.status(verify=False), actions.evaluations.status())


def scroll_page(parent):
    import tkinter as tk
    from tkinter import ttk
    canvas = tk.Canvas(parent, highlightthickness=0)
    scrollbar = ttk.Scrollbar(parent, orient='vertical', command=canvas.yview)
    scrollbar.pack(side='right', fill='y')
    canvas.pack(side='left', fill='both', expand=True)
    canvas.configure(yscrollcommand=scrollbar.set)
    page = ttk.Frame(canvas)
    window = canvas.create_window((0, 0), window=page, anchor='nw')
    page.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
    canvas.bind('<Configure>', lambda e: canvas.itemconfigure(window, width=e.width))
    return page
