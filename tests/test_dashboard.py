import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_performance_explains_missing_evaluations(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=30)
        app.sidebar.radio[0].set_value("Model Performance").run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        captions = " ".join(item.value for item in app.caption)
        self.assertEqual(captions.count("No locally reproduced metrics are shown."), 3)
        self.assertEqual(sum("No matching evaluation results" in item.value for item in app.info), 3)

    def test_pages_load_without_models(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=20)
        for page in ("Home", "Medical Image Lab", "AI Chatbot", "Model Performance",
                     "Research Report", "About"):
            app.sidebar.radio[0].set_value(page).run(timeout=20)
            self.assertEqual(len(app.exception), 0, page)


if __name__ == "__main__":
    unittest.main()
