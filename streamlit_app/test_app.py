"""Verify the handed-over pipeline and Streamlit UI without retraining."""
import io
import unittest
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, RocCurveDisplay
from predict import ROOT, FEATURES, load_model, predict_frame, prepare_features

class TestPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()
        cls.data = pd.read_csv(ROOT / "data" / "banknote_authentication.csv").drop_duplicates()
    def test_test_split(self):
        _, X, _, y = train_test_split(self.data[FEATURES], self.data["class"],
                                      test_size=.3, random_state=42, stratify=self.data["class"])
        result = predict_frame(self.model, X)
        self.assertEqual(len(X), 405)
        self.assertEqual(accuracy_score(y, result.predicted_class), 1.0)
        self.assertEqual(f1_score(y, result.predicted_class), 1.0)
        self.assertEqual(roc_auc_score(y, result.probability_fake), 1.0)
        self.assertTrue(np.allclose(result.probability_fake + result.probability_genuine, 1))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.3))
        RocCurveDisplay.from_predictions(y, result.probability_fake, name="SVM", ax=ax)
        ax.plot([0,1], [0,1], "--", color="gray", label="Random classifier")
        ax.set_title("ROC – SVM on held-out test set (n=405)")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(ROOT / "results" / "figures" / "svm_test_roc.png", dpi=160)
        plt.close(fig)
    def test_batch(self):
        source = pd.read_csv(ROOT / "data" / "sample_input.csv")
        result = predict_frame(self.model, source)
        self.assertEqual(len(result), 6)
        self.assertEqual(set(result.predicted_class), {0,1})
        self.assertEqual(len(pd.read_csv(io.StringIO(result.to_csv(index=False)))), 6)
        alias = source.rename(columns={"skew":"skewness","curtosis":"kurtosis"})
        self.assertTrue(prepare_features(alias).equals(prepare_features(source)))
    def test_invalid(self):
        with self.assertRaises(ValueError):
            prepare_features(pd.DataFrame({"variance":[0]}))
        with self.assertRaises(ValueError):
            prepare_features(pd.DataFrame([[1,float("nan"),2,3]], columns=FEATURES))
    def test_streamlit_manual(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(ROOT / "streamlit_app" / "app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 3)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("TIỀN THẬT" in s.value for s in app.success))
        # Use a known class 1 sample for the second manual test.
        fake = self.data[self.data["class"] == 1].iloc[0]
        for widget, feature in zip(app.number_input, ["variance","curtosis","skew","entropy"]):
            # Find the correct feature by widget label rather than visual order.
            mapping = {"Variance":"variance","Skewness":"skew","Curtosis":"curtosis","Entropy":"entropy"}
            widget.set_value(float(fake[mapping[widget.label]]))
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("TIỀN GIẢ" in s.value for s in app.warning))

if __name__ == "__main__":
    unittest.main(verbosity=2)
