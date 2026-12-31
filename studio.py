"""Local desktop preview. The CLI is the single conversion and export engine."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageTk, ImageDraw
import numpy as np
from weft.grid_recover import exact_grid
from weft.sources import read_source
from spriteweft import VERSION, split
from weft.studio_locale import translate, LANGUAGES, SUPPORT_COPY

INK = '#19243a'
MUTED = '#59687b'
ACCENT = '#087768'
PAPER = '#f6f8fa'
DARK = '#111a28'
MODES = ('Pixel blocks', 'Size per frame', 'Detect grid', 'Keep resolution', 'Auto animation', 'Detect grid independently', 'Size per frame + local alignment')
ALPHAS = {'Automatic': None, 'Preserve': 'preserve', 'Area cutoff': 'area', 'Center cutoff': 'center'}


def publish(result, parent, stem):
    """Copy the approved files together, without replacing an earlier export."""
    folder = parent / (stem + ' - SpriteWeft')
    n = 2
    while folder.exists():
        folder = parent / f'{stem} - SpriteWeft ({n})'
        n += 1
    with tempfile.TemporaryDirectory(dir=parent, prefix='.spriteweft-') as work:
        shutil.copytree(result, Path(work) / 'result')
        (Path(work) / 'result').rename(folder)
    return folder


def checker(w, h):
    tile = Image.new('RGB', (24, 24), '#273448')
    draw = ImageDraw.Draw(tile)
    for i in (0, 12):
        draw.rectangle((i, i, i+11, i+11), fill='#334257')
    board = Image.new('RGB', (w, h))
    for y in range(0, h, 24):
        for x in range(0, w, 24):
            board.paste(tile, (x, y))
    return board


class Studio:
    def __init__(self, root, language="en"):
        self.language = language
        self._texts = {}
        self._combos = {}
        self._tabs = []
        self.root = root
        root.title('SpriteWeft   •   ' + VERSION)
        root.geometry(f'1140x{min(765, root.winfo_screenheight()-85)}')
        root.minsize(880, 680)
        root.configure(bg=DARK)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.option_add('*Font', '{Segoe UI} 10')
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('.', font=('Segoe UI', 10), background=PAPER, foreground=INK)
        style.configure('TCombobox', fieldbackground='white', padding=3)
        style.map('TCombobox', fieldbackground=[('readonly', 'white')])
        style.configure('TEntry', fieldbackground='white', padding=4)
        style.configure('TButton', padding=7, borderwidth=0, background='#e3e9ee')
        style.configure('Action.TButton', foreground='white', background=ACCENT)
        style.map('Action.TButton', background=[('disabled', '#68798a'), ('active', '#096355')])
        style.map('TCheckbutton', background=[('active', PAPER)])

        self.path = self.process = self.temp = self.timer = None
        self.before, self.after = [], []
        self.index, self.zoom, self.divider = 0, 1, .5
        self.focus = (.5, .5)
        self.board = None
        self._source_cache = None
        self._blink_mode = 'divider'  # 'divider' | 'original' | 'result' | 'diff'
        self._show_grid = False
        self.vars = {}
        panel = tk.Frame(root, bg=PAPER, padx=20, pady=8)
        panel.pack(side='left', fill='y')
        tk.Label(panel, text='SpriteWeft', font=('Segoe UI', 19, 'bold'),
                 fg=INK, bg=PAPER).pack(anchor='w')
        ttk.Button(panel, text='Open PNG, JPEG, GIF or WebP…', command=self.open).pack(fill='x', pady=(5, 6))

        def field(key, label, initial, options=None, parent=panel):
            line = tk.Frame(parent, bg=PAPER)
            line.pack(fill='x', pady=1)
            tk.Label(line, text=label, fg=MUTED, bg=PAPER, width=13, anchor='w').pack(side='left')
            var = self.vars[key] = tk.StringVar(value=initial)
            if options:
                display = tk.StringVar(value=self.t(str(initial)))
                widget = ttk.Combobox(line, values=[self.t(str(option)) for option in options],
                                      state='readonly', width=19, textvariable=display)
                choices = tuple(map(str, options))
                self._combos[key] = (widget, display, choices)
                def selected(_event):
                    i = widget.current()
                    if i >= 0:
                        var.set(choices[i])
                widget.bind('<<ComboboxSelected>>', selected)
                var.trace_add('write', lambda *_: display.set(self.t(var.get())))
            else:
                widget = ttk.Entry(line, width=19, textvariable=var)
            widget.pack(side='right', fill='x', expand=True)
            return widget

        def check(key, label, parent=panel):
            var = self.vars[key] = tk.BooleanVar()
            box = ttk.Checkbutton(parent, text=label, variable=var)
            box.pack(fill='x', pady=1)
            return box

        def title(text):
            tk.Label(panel, text=text, bg=PAPER, fg=ACCENT, font=('Segoe UI', 9, 'bold')).pack(anchor='w', pady=(5, 2))

        field('layout', 'Layout C × R', 'Auto')
        field('mode', 'Method', MODES[0], MODES)
        self.period = field('period', 'Block size (px)', '2', list(range(2, 17)))
        self.size = field('size', 'Target W × H', '128x128')
        self.alpha = field('alpha', 'Alpha', 'Automatic', list(ALPHAS))
        field('colors', 'Colors', 'Original colors', ['Original colors', 8, 16, 32, 64, 96, 128, 192, 256])
        tabs = ttk.Notebook(panel)
        tabs.pack(fill='x',pady=(6,0))
        quality = ttk.Frame(tabs,padding=4)
        finish = ttk.Frame(tabs,padding=4)
        tabs.add(quality,text='Quality')
        tabs.add(finish,text='Finish')
        self._tabs.extend([(tabs, quality, 'Quality'), (tabs, finish, 'Finish')])
        self.grid_fit = check('grid_fit', 'Adjust irregular grid',quality)
        self.shapes = check('shapes', 'Refine shapes and strokes',quality)
        check('protect', 'Protect palette details',quality)
        self.motion = check('motion', 'Stabilize shapes (3+ frames)',quality)
        self.stabilize = field('stabilize', 'Color stability', 'Off', ['Off','Palette v2','By master (RGB)','Motion consensus (RGB)'],quality)
        self.reference_master = field('reference_master','Master PNG (optional)','',parent=quality)
        ttk.Button(quality,text='Choose native master PNG',command=self.choose_reference_master).pack(fill='x')
        for key in ('grid_fit','shapes','protect','motion'):
            self.vars[key].set(True)
        self.remove_bg = check('remove_bg', 'Remove opaque white background',finish)
        self.vars['remove_bg'].set(True)
        self.clean = check('clean', 'Clean edges and halos',finish)
        self.restore = check('restore', 'Recover fine details',finish)
        self.grain = check('grain', 'Reduce grain',finish)
        for key,label in [('art','Group tones'),('aa','Smooth lines')]:
            field(key,label,'Off',['Off','Soft','Strong'],finish)
        field('deblend','Deblend edges','Off',['Off','Conservative','Strong'],finish)
        self.reconstruct = field('reconstruct','Cell estimator','Medoid',['Medoid','PSF core','PSF color inverse (exp.)','Inverse arb'],quality)
        title('EXPORT')
        field('scale', 'Export scale', '1×', ['Study 800%']+[f'{i}×' for i in range(1, 13)])
        field('time', 'Time (ms)', '')
        check('frames', 'Save individual PNGs')
        field('loop', 'Loop', 'Automatic', ['Automatic', 'GIF + WebP', 'WebP only'])
        self.save_button = ttk.Button(panel, text='Save result…', style='Action.TButton',
                                      command=self.save, state='disabled')
        self.save_button.pack(side='bottom', fill='x', pady=(5, 0))
        self.preview = ttk.Button(panel, text='Update preview', command=self.convert)
        self.preview.pack(side='bottom', fill='x', pady=(4, 0))

        head = tk.Frame(root, bg=DARK, padx=16, pady=12)
        head.pack(fill='x')
        self.name = tk.Label(head, text='Comparison', bg=DARK, fg='white', anchor='w',
                             font=('Segoe UI', 11, 'bold'))
        self.language_var = tk.StringVar(value=LANGUAGES[self.language])
        picker = ttk.Combobox(head, values=list(LANGUAGES.values()), textvariable=self.language_var,
                              state='readonly', width=17)
        picker.pack(side='right', padx=(8, 0))
        picker.bind('<<ComboboxSelected>>', lambda _e: self.set_language(
            next(key for key, label in LANGUAGES.items() if label == self.language_var.get())))
        for text, factor in (('＋', 2), ('Fit', 0), ('−', .5)):
            ttk.Button(head, text=text, width=6, command=lambda f=factor: self.magnify(f)).pack(side='right', padx=2)
        self.grid_button = ttk.Button(head, text='Grid', width=6, command=self.toggle_grid)
        self.grid_button.pack(side='right', padx=(2, 6))
        self.diff_button = ttk.Button(head, text='Diff', width=6, command=self.toggle_diff)
        self.diff_button.pack(side='right', padx=2)
        self.blink_button = ttk.Button(head, text='A/B', width=5, command=self.toggle_blink)
        self.blink_button.pack(side='right', padx=2)
        self.name.pack(side='left', fill='x', expand=True)
        footer = tk.Frame(root, bg=DARK, padx=16, pady=12)
        footer.pack(side='bottom', fill='x')
        self.status = tk.Label(footer, text='Open an image to begin.', fg='#b9ccd9', bg=DARK,
                               wraplength=510, anchor='w', justify='left')
        self.status.pack(fill='x', pady=(0, 9))
        ttk.Button(footer, text='‹', width=3, command=lambda: self.step(-1)).pack(side='left')
        self.play_button = ttk.Button(footer, text='Play', command=self.play)
        self.play_button.pack(side='left', padx=4)
        ttk.Button(footer, text='›', width=3, command=lambda: self.step(1)).pack(side='left')
        self.counter = tk.Label(footer, bg=DARK, fg='white')
        self.counter.pack(side='left', padx=10)
        ttk.Button(footer, text='Support the project', command=self.support).pack(side='right')
        self.canvas = tk.Canvas(root, bg=DARK, highlightthickness=0, cursor='sb_h_double_arrow')
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', self.draw)
        self.canvas.bind('<B1-Motion>', self.slide)
        self.canvas.bind('<Button-1>', self.slide)
        self.canvas.bind('<MouseWheel>', lambda e: self.magnify(2 if e.delta>0 else .5))
        self.canvas.bind('<Button-3>', self.pan_start)
        self.canvas.bind('<B3-Motion>', self.pan)
        root.bind('<Control-o>', lambda e: self.open())
        root.bind('<Control-s>', lambda e: self.save())
        root.bind('<Return>', lambda e: self.convert())
        root.bind('<b>', lambda e: self.toggle_blink())
        root.bind('<d>', lambda e: self.toggle_diff())
        root.bind('<g>', lambda e: self.toggle_grid())
        root.bind('<space>', lambda e: self.toggle_blink())
        for var in self.vars.values():
            var.trace_add('write', self.changed)
        self._capture_texts(root)
        self.set_language(self.language)
        self.changed()

    def t(self, value, **fields):
        return translate(value, self.language).format(**fields) if fields else translate(value, self.language)

    def _set_text(self, widget, message, **fields):
        renderer = message if callable(message) else lambda: self.t(message, **fields)
        self._texts[widget] = renderer
        widget.configure(text=renderer())

    def _capture_texts(self, parent):
        for widget in parent.winfo_children():
            value = widget.cget('text') if isinstance(widget, (tk.Label, ttk.Label, ttk.Button, ttk.Checkbutton)) else ''
            if value and widget not in self._texts:
                self._texts[widget] = lambda value=value: self.t(value)
            self._capture_texts(widget)

    def set_language(self, language):
        if language not in LANGUAGES:
            raise ValueError('Unknown language')
        self.language = language
        self.language_var.set(LANGUAGES[language])
        for widget, renderer in self._texts.items():
            widget.configure(text=renderer())
        for key, (widget, display, choices) in self._combos.items():
            widget.configure(values=[self.t(option) for option in choices])
            display.set(self.t(self.vars[key].get()))
        for tabs, tab, name in self._tabs:
            tabs.tab(tab, text=self.t(name))
        self.draw()

    def support(self):
        messagebox.showinfo(self.t('Support the project'), SUPPORT_COPY[self.language], parent=self.root)

    def choose_reference_master(self):
        path=filedialog.askopenfilename(filetypes=[('Native PNG','*.png')])
        if path:self.vars['reference_master'].set(path)

    def changed(self, *_):
        mode = self.vars['mode'].get()
        self.period.configure(state='readonly' if mode == MODES[0] else 'disabled')
        self.size.configure(state='normal' if mode in (MODES[1],MODES[6]) else 'disabled')
        direct = mode == MODES[3]
        self.shapes.configure(state='disabled' if direct else 'normal')
        self.grid_fit.configure(state='disabled' if direct else 'normal')
        self.motion.configure(state='normal' if not direct and mode not in (MODES[5],MODES[6]) and self.has_sequence() else 'disabled')
        self.alpha.configure(state='disabled' if direct else 'readonly')
        for box in (self.clean, self.restore):
            box.configure(state='disabled' if direct or mode == MODES[4] else 'normal')
        self.stabilize.configure(state='disabled' if mode == MODES[4] else 'readonly')
        self.reconstruct.configure(state='disabled' if direct or mode == MODES[4] else 'readonly')
        self.grain.configure(state='disabled' if self.vars['stabilize'].get() in ('By master (RGB)','Motion consensus (RGB)') else 'normal')
        self.reference_master.configure(state='normal' if self.vars['stabilize'].get()=='Motion consensus (RGB)' else 'disabled')
        self.save_button.configure(state='disabled')
        if self.path:
            self._set_text(self.status, 'Settings changed. Update the preview before saving.')

    def open(self, path=None):
        path = path or filedialog.askopenfilename(filetypes=[(self.t('Images'), '*.png *.jpg *.jpeg *.gif *.webp *.apng')])
        if not path:
            return
        try:
            source, layout, times = read_source(Path(path))
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            messagebox.showerror(self.t('Could not open'), str(exc), parent=self.root)
            return
        self.cancel()
        self.path = Path(path).resolve()
        self.vars['layout'].set('Auto' if times is None else '%dx%d' % layout)
        self.vars['time'].set('')
        self.vars['loop'].set('Automatic')
        self.vars['stabilize'].set('Off')
        self.vars['deblend'].set('Off')
        self.before, self.after = split(source, layout), []
        self._source_cache = (self.path, list(layout), self.before)
        self._blink_mode = 'divider'
        self.times = times or []
        w, h = self.before[0].size
        block = max(2, (max(w,h)+1023)//1024)
        self.vars['period'].set(str(block))
        self.vars['size'].set(f'{(w+block-1)//block}x{(h+block-1)//block}')
        large_animation = bool(times and w*h*len(self.before)>16_000_000)
        has_alpha = any(frame.getchannel('A').getextrema()[0]<255 for frame in self.before)
        if has_alpha:
            self.vars['remove_bg'].set(False)
        mode = MODES[1] if large_animation else (MODES[3] if times or max(w, h)<=128 else MODES[0])
        if large_animation:
            # Avoid eagerly exporting a high-resolution 32+ MP raw cycle or
            # running expensive shape recovery before the user chooses its grid.
            for key in ('grid_fit','shapes','protect','motion'):
                self.vars[key].set(False)
            self.vars['alpha'].set('Preserve')
        elif exact_grid(self.before, (4,1024), 1024) or (not times and max(w, h)>512):
            mode = MODES[2]
        self.vars['mode'].set(mode)
        self._set_text(self.name, lambda: f'{self.path.name[:36]}   ·   {w} × {h}')
        self.index = 0
        self.magnify(0)
        if large_animation:
            self._set_text(self.status, 'Large RAW animation. Enter the native frame size and update the preview.')
        else:
            self.convert()

    def has_sequence(self):
        try:
            columns,rows=map(int,self.vars['layout'].get().lower().split('x'))
            return columns*rows>=3
        except ValueError:
            return False

    def arguments(self):
        v = {key: var.get() for key, var in self.vars.items()}
        options = []
        if v['layout'].strip().lower()!='auto':
            options += ['--layout', v['layout']]
        options += ['--study'] if v['scale']=='Study 800%' else ['--export-scale', str(100*int(v['scale'][:-1]))]
        modes = (['--period', v['period']], ['--size', v['size']], ['--auto'], ['--export-only'], ['--auto-animation'], ['--auto','--framewise'], ['--size',v['size'],'--framewise'])
        options += modes[MODES.index(v['mode'])]
        if v['mode'] != MODES[3]:
            if ALPHAS[v['alpha']] is not None:
                options += ['--alpha', ALPHAS[v['alpha']]]
            if not v['remove_bg']:
                options.append('--no-remove-white-bg')
            if v['shapes']:
                options.append('--refine-shapes')
            if v['grid_fit']:
                options.append('--adaptive-grid')
            elif v['mode'] in (MODES[2],MODES[4],MODES[5],MODES[6]):
                options.append('--no-adaptive-grid')
            if v['motion'] and self.has_sequence() and v['mode'] not in (MODES[5],MODES[6]):
                options.append('--stabilize-shapes')
            if v['clean'] and v['mode'] != MODES[4]:
                options.append('--clean-pixel-art')
            if v['restore'] and v['mode'] != MODES[4]:
                options.append('--restore-details')
        if v['colors'] != 'Original colors':
            options += ['--colors', v['colors']]
        if v['protect']:
            options.append('--protect-details')
        for key,flag in [('art','--art-colors'),('aa','--pixel-aa')]:
            if v[key]!='Off':
                options += [flag,'soft' if v[key]=='Soft' else 'strong']
        if v['deblend']!='Off':
            options += ['--deblend', v['deblend'].lower()]
        rec_map = {'Medoid': 'medoid', 'PSF core': 'psf_core', 'PSF color inverse (exp.)': 'psf_core', 'Inverse arb': 'inverse_arb'}
        if v['mode'] not in (MODES[3], MODES[4]) and rec_map.get(v['reconstruct'], 'medoid') != 'medoid':
            options += ['--reconstruct', rec_map[v['reconstruct']]]
            if v['reconstruct']=='PSF color inverse (exp.)': options.append('--psf-color-inverse')
        if v['time'].strip():
            options += ['--durations' if ',' in v['time'] else '--frame-ms', v['time'].strip()]
        if v['loop'] == 'GIF + WebP':
            options.append('--lossless-loop')
        elif v['loop'] == 'WebP only':
            options.append('--webp-only')
        if v['stabilize']=='Motion consensus (RGB)' and v['mode']!=MODES[4]:
            options=[x for x in options if x not in ('--refine-shapes','--stabilize-shapes','--clean-pixel-art','--restore-details')]
            options.append('--motion-consensus')
            if v['loop'] in ('GIF + WebP','WebP only'):options.append('--loop')
            if v.get('reference_master','').strip():options += ['--reference-master-file',v['reference_master'].strip()]
        elif v['stabilize']=='By master (RGB)' and v['mode']!=MODES[4]:
            options.append('--master-stabilize')
        else:
            if v['grain']:options.append('--micrograin')
            if v['stabilize']=='Palette v2' and v['mode']!=MODES[4]:options.append('--stabilize-palette')
        if v['frames']:options.append('--frames')
        return options

    def cancel(self):
        self.stop()
        if self.process:
            self.root.after_cancel(self.poll_id)
            self.process.kill()
            self.process.wait()
            self.process = None
        if self.temp:
            self.temp.cleanup()
            self.temp = None
        self._set_text(self.preview, 'Update preview')
        self.save_button.configure(state='disabled')

    def convert(self):
        if self.process:
            self.cancel()
            self._set_text(self.status, 'Conversion cancelled.')
            return
        if not self.path:
            self.open()
            return
        if self.vars['reconstruct'].get()=='PSF color inverse (exp.)':
            if self.vars['mode'].get()!=MODES[1] or self.vars['grid_fit'].get():
                self._set_text(self.status, 'PSF color inverse requires Size per frame without local grid alignment.')
                return
        if self.vars['deblend'].get()!='Off':
            if self.vars['aa'].get()!='Off':
                self._set_text(self.status, 'Deblend and Smooth lines cannot be combined.')
                return
            if self.vars['stabilize'].get() in ('By master (RGB)','Motion consensus (RGB)') and self.vars['mode'].get()!=MODES[4]:
                self._set_text(self.status, 'Deblend and master RGB stability cannot be combined.')
                return
        self.cancel()
        self.temp = tempfile.TemporaryDirectory()
        self.result = Path(self.temp.name) / 'result'
        self.options = self.arguments()
        cmd = [sys.executable, '-X', 'utf8', '-B', str(Path(__file__).with_name('spriteweft.py')),
               str(self.path), '--out', str(self.result), *self.options]
        self.log = self.result.with_suffix('.log')
        with self.log.open('wb') as log:
            self.process = subprocess.Popen(cmd, stdout=log, stderr=log,
                                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self._set_text(self.status, 'Converting and verifying output…')
        self._set_text(self.preview, 'Cancel')
        self.poll_id = self.root.after(80, self.poll)

    def poll(self):
        if self.process.poll() is None:
            self.poll_id = self.root.after(80, self.poll)
            return
        code = self.process.returncode
        self.process = None
        self._set_text(self.preview, 'Update preview')
        if self.arguments() != self.options:
            self.changed()
            return
        if code:
            error = self.log.read_text(encoding='utf-8', errors='replace').strip().splitlines()
            detail = error[-1].split('error: ')[-1] if error else ''
            self._set_text(self.status, lambda: self.t('Conversion failed.') + ('\n' + detail if detail else ''))
            return
        self.stop()
        try:
            self.show_result()
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            self._set_text(self.status, 'Could not open the preview. {detail}', detail=str(exc))

    def show_result(self):
        report = json.loads((self.result / 'report.json').read_text(encoding='utf-8'))
        if report['mode'] == 'grid-diagnostic-only':
            guess = '%d × %d' % tuple(report['grid_search']['chosen']['size'])
            self.after = []
            if report.get('framewise'):
                bad=', '.join(f'{z["frame"]}: {z["size"][0]}x{z["size"][1]}' for z in report['grid_search']['per_frame'] if z['status']!='supported')
                self._set_text(self.status, 'Uncertain frames: {frames}. Review the report or specify a confirmed native size.', frames=bad)
                self.draw()
                return
            self._set_text(self.status, 'Uncertain grid. Best candidate: {guess} px. Set Size per frame or use Pixel blocks.', guess=guess)
            self.draw()
            return
        layout = report['layout']
        if self._source_cache and self._source_cache[0] == self.path and self._source_cache[1] == list(layout):
            before = self._source_cache[2]
        else:
            before = split(read_source(self.path, layout)[0], layout)
            self._source_cache = (self.path, list(layout), before)
        native_name = report.get('native_file') or 'spritesheet.png'
        native_path = self.result / native_name
        w, h = report['slot_size']
        with Image.open(native_path) as sheet:
            if sheet.size == (w * layout[0], h * layout[1]):
                native = sheet
            else:
                # Undo only the integer export zoom to keep the preview lightweight.
                native = sheet.resize((w*layout[0], h*layout[1]), Image.Resampling.NEAREST)
            self.after = split(native.convert('RGBA'), layout)
            if 'native_boxes' in report:
                self.after=[f.crop(box) for f,box in zip(self.after,report['native_boxes'])]
        self.before = before
        self._set_text(self.name, lambda: f'{self.path.name[:36]}   ·   {before[0].width} × {before[0].height}')
        self.times = report.get('duration_ms', [])
        self.index = 0
        output = '%d × %d' % tuple(report['export_atlas_size'])
        cc_changed = sum(r.get('changed', r.get('changed_pixels', 0)) for r in report.get('cluster_contrast', {}).get('frames', []))
        changes = (
            report.get('shape_refinement',{}).get('changed',0)
            + report.get('object_contours',{}).get('changed',0)
            + report.get('surface_colors',0)
            + report.get('outline_weight',{}).get('changed',0)
            + report.get('deblend',{}).get('changed',0)
            + report.get('micrograin',{}).get('changed',0)
            + report.get('art_colors',{}).get('changed',0)
            + report.get('pixel_aa',{}).get('changed',0)
            + cc_changed
            + report.get('temporal_palette',{}).get('changed_pixel_colors',0)
            + report.get('master_stabilization',{}).get('changed_pixel_colors',0)
            + report.get('motion_consensus',{}).get('changed_pixel_colors',0)
        )
        def render_status():
            summary = self.t('   ·   {changes} shape and color adjustments', changes=changes) if changes else ''
            grid = self.t('{w} × {h} px per frame', w=w, h=h)
            if 'native_boxes' in report:
                grid = self.t('{count} frames with different grids', count=len(before))
            if report.get('framewise'):
                rows=report['grid_search']['per_frame']
                sizes=', '.join(f'{z["frame"]}: {z["size"][0]}x{z["size"][1]}' for z in rows[:8])
                grid=self.t('Independent grids: {sizes}', sizes=sizes+(' ...' if len(rows)>8 else ''))
            elif report.get('layout_detection'):
                grid = self.t('{count} panels of {w} × {h} px', count=len(before), w=w, h=h)
            return self.t('{grid}   ·   PNG: {output} px{summary}\nDrag the divider to compare. Right-click and drag to pan.',
                          grid=grid, output=output, summary=summary)
        self._set_text(self.status, render_status)
        self.save_button.configure(state='normal')
        self.draw()

    def save(self):
        if self.save_button.instate(['disabled']):
            return
        parent = filedialog.askdirectory(title=self.t('Choose where to save the result folder'), initialdir=self.path.parent)
        if parent:
            try:
                folder = publish(self.result, Path(parent), self.path.stem)
            except OSError as exc:
                messagebox.showerror(self.t('Could not save'), str(exc), parent=self.root)
                return
            previous = self._texts[self.status]
            self._set_text(self.status, lambda: previous().splitlines()[0] + '\n' + self.t('Saved to {folder}', folder=folder))

    def slide(self, event):
        self.divider = min(1., max(0., event.x / self.canvas.winfo_width()))
        self.draw()

    def pan_start(self, event):
        self.origin = (event.x, event.y, self.focus)

    def pan(self, event):
        x, y, (u, v) = self.origin
        self.focus = (u+(x-event.x)/self.canvas.winfo_width()/self.zoom,
                      v+(y-event.y)/self.canvas.winfo_height()/self.zoom)
        self.draw()

    def magnify(self, factor):
        self.zoom = min(32, max(1, self.zoom*factor))
        self.draw()

    def toggle_blink(self):
        if not self.after:
            return
        if self._blink_mode == 'original':
            self._blink_mode = 'result'
        elif self._blink_mode == 'result':
            self._blink_mode = 'divider'
        else:
            self._blink_mode = 'original'
        self.draw()

    def toggle_diff(self):
        if not self.after:
            return
        self._blink_mode = 'divider' if self._blink_mode == 'diff' else 'diff'
        self.draw()

    def toggle_grid(self):
        self._show_grid = not self._show_grid
        self.draw()

    def _build_diff_image(self, ref, res):
        nn_ref = np.asarray(ref.resize(res.size, Image.Resampling.NEAREST).convert('RGBA'))
        arr_res = np.asarray(res.convert('RGBA'))
        diff = np.any(nn_ref != arr_res, axis=-1)
        vis = arr_res[..., :3].astype(np.float32).copy()
        vis[~diff] *= 0.35
        vis[diff] = np.clip(vis[diff] * 0.25 + np.array([255.0, 64.0, 148.0]) * 0.75, 0, 255)
        out = np.dstack([vis.astype(np.uint8), np.full(diff.shape, 255, dtype=np.uint8)])
        return Image.fromarray(out)

    def draw(self, event=None):
        canvas = self.canvas
        canvas.delete('all')
        W, H = canvas.winfo_width(), canvas.winfo_height()
        if not self.before or min(W,H)<8:
            canvas.create_text(W/2, H/2, text='PNG   /   JPEG   /   GIF   /   WebP', fill='#93aabe', font=('Segoe UI', 18))
            return
        ref = self.before[self.index]
        scale = min(W/ref.width, H/ref.height)
        w, h = max(1,round(ref.width*scale)), max(1,round(ref.height*scale))
        if self.board is None or self.board.size != (w,h):
            self.board = checker(w,h)
        out = self.board.copy()
        half = .5/self.zoom
        u,v = self.focus = tuple(min(1-half, max(half,t)) for t in self.focus)
        left, top = (W-w)//2, (H-h)//2
        cut = min(w,max(0,round(W*self.divider)-left))
        res = self.after[self.index] if self.after else None
        mode = self._blink_mode if res is not None else 'original'
        if mode == 'original':
            slices = ((ref, 0, w),)
        elif mode == 'result':
            slices = ((res, 0, w),)
        elif mode == 'diff':
            slices = ((self._build_diff_image(ref, res), 0, w),)
        else:
            slices = ((ref, 0, cut), (res, cut, w))
        for im, start, end in slices:
            if im is None or start==end:
                continue
            region = ((u-half)*im.width, (v-half)*im.height, (u+half)*im.width, (v+half)*im.height)
            scaled = im.resize((w,h), Image.Resampling.NEAREST, box=region).crop((start,0,end,h))
            out.paste(scaled,(start,0),scaled)
        self.photo = ImageTk.PhotoImage(out)
        canvas.create_image(left,top,anchor='nw',image=self.photo)
        # Optional native pixel grid overlay when zoomed >= 4x and cells are >= 4 canvas px wide.
        if self._show_grid and res is not None and self.zoom >= 4:
            cw_px = w / max(1, res.width * (2 * half))
            ch_px = h / max(1, res.height * (2 * half))
            if min(cw_px, ch_px) >= 4.0:
                x_lo, x_hi = (u - half) * res.width, (u + half) * res.width
                y_lo, y_hi = (v - half) * res.height, (v + half) * res.height
                for gx in range(int(x_lo), int(x_hi) + 2):
                    sx = left + (gx - x_lo) / (2 * half * res.width) * w
                    if left <= sx <= left + w:
                        canvas.create_line(sx, top, sx, top + h, fill='#54ebca', stipple='gray25')
                for gy in range(int(y_lo), int(y_hi) + 2):
                    sy = top + (gy - y_lo) / (2 * half * res.height) * h
                    if top <= sy <= top + h:
                        canvas.create_line(left, sy, left + w, sy, fill='#54ebca', stipple='gray25')
        if self.after:
            if mode == 'divider':
                x = left+cut
                canvas.create_line(x,top,x,top+h,fill='#54ebca',width=2)
                canvas.create_oval(x-8,H//2-8,x+8,H//2+8,fill='#54ebca',outline='')
                for pos, label in ((left+48,'Original'), (left+w-48,'Result')):
                    canvas.create_rectangle(pos-42,top+8,pos+42,top+34,fill=DARK,outline='')
                    canvas.create_text(pos,top+21,text=self.t(label),fill='white')
            else:
                tag = {'original': 'Original', 'result': 'Result', 'diff': 'Diff'}.get(mode, 'Result')
                pos = left + w // 2
                canvas.create_rectangle(pos-46,top+8,pos+46,top+34,fill=DARK,outline='')
                canvas.create_text(pos,top+21,text=self.t(tag),fill='#54ebca' if mode=='diff' else 'white')
        self.counter.configure(text=f'{self.index+1} / {len(self.before)}    ·    {self.zoom:g}×')

    def step(self, delta):
        if self.before:
            self.index = (self.index+delta) % len(self.before)
            self.draw()

    def stop(self):
        if self.timer:
            self.root.after_cancel(self.timer)
            self.timer = None
        self._set_text(self.play_button, 'Play')

    def play(self):
        if self.timer:
            self.stop()
        elif len(self.before)>1:
            self._set_text(self.play_button, 'Pause')
            self.tick()

    def tick(self):
        delay = self.times[self.index] if self.times else 120
        self.timer = self.root.after(max(1,round(delay)), self.advance)

    def advance(self):
        self.step(1)
        self.tick()

    def close(self):
        self.cancel()
        self.root.destroy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SpriteWeft desktop')
    parser.add_argument('image', nargs='?')
    parser.add_argument('--lang', choices=LANGUAGES, default='en')
    args = parser.parse_args()
    window = tk.Tk()
    app = Studio(window, args.lang)
    if args.image:
        app.open(args.image)
    window.mainloop()
