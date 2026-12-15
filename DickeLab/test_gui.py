"""Проверка интерфейса с виртуальными нажатиями. Нужен графический экран."""
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
import unittest
from main import App


class Interface(unittest.TestCase):
    def test_tabs(self):
        with tempfile.TemporaryDirectory() as folder, patch("main.messagebox.showerror",
                side_effect=AssertionError("Ошибка интерфейса")):
            app = App()
            app.withdraw()
            app.update()
            try:
                for i in range(5):
                    app.book.select(i)
                    app.update()
                    self.assertEqual(app.tab,i)
                    if i == 4:
                        app.profile.set("IQM Garnet")
                    app.run_button.invoke()
                    end = time.monotonic()+60
                    while app.busy and time.monotonic()<end:
                        app.update()
                        time.sleep(.02)
                    self.assertFalse(app.busy)
                    self.assertTrue(app.records)
                    if i in (0,1):
                        app.next.invoke()
                        self.assertEqual(app.pages[i],1)
                    if i == 3:
                        for mode in ["Радиус","Гейты","Поверхность"]:
                            app.mode.set(mode)
                            app.canvas.draw()
                    for ext in ["csv","png"]:
                        path = Path(folder)/f"tab{i}.{ext}"
                        with patch("main.filedialog.asksaveasfilename",return_value=str(path)):
                            app.export(ext)
                        self.assertGreater(path.stat().st_size,50)
            finally:
                app.pool.shutdown()
                app.destroy()


if __name__ == "__main__":
    unittest.main()
