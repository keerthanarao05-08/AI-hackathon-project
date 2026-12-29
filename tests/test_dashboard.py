import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_pages_load_without_models(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=20)
        for page in ("Home", "Medical Image Lab", "AI Chatbot", "Model Performance",
                     "Research Report", "About"):
            app.sidebar.radio[0].set_value(page).run(timeout=20)
            self.assertEqual(len(app.exception), 0, page)


if __name__ == "__main__":
    unittest.main()
