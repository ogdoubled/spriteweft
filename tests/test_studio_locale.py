"""Verify translated controls never alter conversion settings."""
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from studio import Studio, MODES
from weft.studio_locale import translate, PT_BR, SUPPORT_COPY

class LocaleTests(unittest.TestCase):
    def test_format_fields(self):
        for english, portuguese in PT_BR.items():
            import string
            fields = lambda text: {n for _, n, _, _ in string.Formatter().parse(text) if n}
            self.assertEqual(fields(english), fields(portuguese), english)
        self.assertIn("donation", SUPPORT_COPY["en"])
        self.assertIn("doação", SUPPORT_COPY["pt-BR"])

    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        self.root.withdraw()
        self.app = Studio(self.root)
        self.root.update_idletasks()

    def tearDown(self):
        if hasattr(self, "root"):
            self.root.update_idletasks()
            self.app.close()

    def test_all_combos_and_arguments(self):
        app = self.app
        for key, (widget, display, canonical) in app._combos.items():
            for i, value in enumerate(canonical):
                app.set_language("en")
                app.vars[key].set(value)
                before = app.arguments()
                app.set_language("pt-BR")
                self.assertEqual(display.get(), translate(value, "pt-BR"), (key, value))
                self.assertEqual(before, app.arguments(), (key, value))
                self.assertEqual(widget.current(), i)
                app.set_language("en")
                self.assertEqual(display.get(), value)
                self.assertEqual(before, app.arguments())
        app.set_language("pt-BR")
        # A real combobox selection must set the canonical value, not its translated label.
        widget, display, choices = app._combos["mode"]
        widget.current(1)
        widget.event_generate("<<ComboboxSelected>>")
        self.root.update()
        self.assertEqual(app.vars["mode"].get(), MODES[1])
        app.vars["mode"].set(MODES[1])
        app.vars["size"].set("64x96")
        self.assertIn("--size", app.arguments())

    def test_framewise_control(self):
        app=self.app
        for mode,flag in [(MODES[5],"--auto"),(MODES[6],"--size")]:
            app.vars["mode"].set(mode);app.vars["layout"].set("2x2")
            self.assertIn("--framewise",app.arguments());self.assertIn(flag,app.arguments())
            self.assertNotIn("--stabilize-shapes",app.arguments())
            app.set_language("pt-BR")
            self.assertEqual(app._combos["mode"][1].get(),translate(mode,"pt-BR"))
            self.assertIn("--framewise",app.arguments())
        app.vars["mode"].set(MODES[1])
        self.assertNotIn("--framewise",app.arguments())
    def test_deblend_ui_and_preview(self):
        app=self.app
        self.assertEqual(app.vars['deblend'].get(),'Off')
        self.assertNotIn('--deblend',app.arguments())
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'native.png'
            from tests.test_deblend import edge
            from PIL import ImageFilter
            edge().filter(ImageFilter.GaussianBlur(.65)).save(source)
            app.open(source)
            app.cancel()
            app.vars['mode'].set(MODES[3])
            app.vars['deblend'].set('Strong')
            app.set_language('pt-BR')
            self.assertEqual(app._combos['deblend'][1].get(),'Forte')
            self.assertIn('--deblend',app.arguments())
            self.assertEqual(app.arguments()[app.arguments().index('--deblend')+1],'strong')
            app.convert()
            until=time.monotonic()+30
            while app.process is not None and time.monotonic()<until:
                self.root.update()
                time.sleep(.04)
            self.assertIsNone(app.process)
            self.assertTrue(app.after)
            import json
            report=json.loads((app.result/'report.json').read_text(encoding='utf-8'))
            self.assertGreater(report['deblend']['changed'],0)
            self.assertEqual(report['deblend']['profile'],'strong')

    def test_live_conversion_and_save(self):
        app = self.app
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp/"source.png"
            small = Image.new("RGBA",(32,40),(0,0,0,0))
            small.paste((100,140,190,255),(8,6,24,34))
            small.resize((128,160),Image.Resampling.NEAREST).save(source)
            app.open(source)
            # Switch while conversion is pending; canonical settings and arguments stay the same.
            options=app.arguments()
            app.set_language("pt-BR")
            self.assertEqual(options, app.arguments())
            until = time.monotonic()+30
            while app.process is not None and time.monotonic()<until:
                self.root.update()
                time.sleep(.04)
            self.assertIsNone(app.process)
            self.assertTrue(app.after)
            self.assertIn("px por quadro", app.status.cget("text"))
            self.assertFalse(app.save_button.instate(["disabled"]))
            previous=app.after[0].tobytes()
            app.set_language("en")
            self.assertIn("px per frame", app.status.cget("text"))
            self.assertEqual(previous, app.after[0].tobytes())
            with patch("studio.filedialog.askdirectory", return_value=str(tmp)):
                app.save()
            self.assertIn("Saved to", app.status.cget("text"))
            app.set_language("pt-BR")
            self.assertIn("Salvo em", app.status.cget("text"))
            self.assertIn("px por quadro", app.status.cget("text"))
            self.assertTrue((tmp/"source - SpriteWeft"/"spritesheet.png").is_file())

if __name__=="__main__": unittest.main()
