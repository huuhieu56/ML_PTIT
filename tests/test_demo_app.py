import json
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.demo_models import DEMO_DIR, MAX_DEMO_CONFIGS, select_configurations


class DemoAppTests(unittest.TestCase):
    def test_selection_is_validation_only_and_matches_notebook(self):
        scores = pd.read_csv('reports/notebook/validation_scores.csv')
        selected = select_configurations(scores)
        manifest = json.loads((DEMO_DIR / 'manifest.json').read_text())
        self.assertEqual(
            [(config['feature'], config['model']) for config in manifest['configurations']],
            list(zip(selected.Feature, selected.Model)),
        )
        self.assertGreaterEqual(len(selected), 1)
        self.assertLessEqual(len(selected), MAX_DEMO_CONFIGS)
        self.assertTrue(selected.mean_macro_f1.is_monotonic_decreasing)
        for config in manifest['configurations']:
            for values in config['tasks'].values():
                self.assertTrue((DEMO_DIR / values['artifact']).is_file())

    def test_ui_predictions_all_configs_and_blank_input(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=45).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual([tab.label for tab in app.tabs], ['Dự đoán', 'So sánh Validation', 'Kết quả Test'])
        manifest = json.loads((DEMO_DIR / 'manifest.json').read_text())
        for config in manifest['configurations']:
            app.selectbox(key='demo_model').set_value(config['id']).run()
            app.text_area(key='review_text').set_value('Sản phẩm tốt, pin lâu, giao hàng nhanh.')
            app.button[0].click().run()
            self.assertEqual(len(app.exception), 0)
            result = app.session_state['prediction']
            self.assertEqual(result['configuration'], config['label'])
            self.assertIn(result['tasks']['sentiment']['value'], [0, 1, 2])
            self.assertIn(result['tasks']['rating']['value'], [1, 2, 3, 4, 5])
            for task in result['tasks'].values():
                if 'SVM' in config['model']:
                    self.assertEqual(task['kind'], 'Decision score')
                else:
                    self.assertEqual(task['kind'], 'Xác suất')
                    self.assertAlmostEqual(sum(task['values']), 1.0, places=6)
        app.text_area(key='review_text').set_value('   ')
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(len(app.warning) > 0)
        self.assertNotIn('prediction', app.session_state)
        # Both benchmark task controls must rerun without dropping or mixing tables.
        for key in ['task_validation', 'task_test']:
            app.radio(key=key).set_value('rating').run()
            self.assertEqual(len(app.exception), 0)


if __name__ == '__main__':
    unittest.main()
