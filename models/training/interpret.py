"""Model interpretation using SHAP and LIME values for credit risk analysis."""

import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Any
import json
import logging

try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelInterpreter:
    """Model interpreter using SHAP values for explainability."""

    def __init__(
        self,
        model_path: str,
        preprocessor_path: str,
        output_dir: str = "models/interpretation",
    ):
        """Initialize model interpreter.

        Args:
            model_path: Path to trained model
            preprocessor_path: Path to preprocessor
            output_dir: Directory to save interpretation outputs
        """
        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Reconstruct preprocessor object
        from utils.preprocessing import DataPreprocessor

        self.preprocessor_obj = DataPreprocessor()
        self.preprocessor_obj.scaler = self.preprocessor["scaler"]
        self.preprocessor_obj.one_hot_encoder = self.preprocessor["one_hot_encoder"]
        self.preprocessor_obj.feature_names = self.preprocessor["feature_names"]
        self.preprocessor_obj._numeric_features = self.preprocessor["numeric_features"]
        self.preprocessor_obj._categorical_features = self.preprocessor[
            "categorical_features"
        ]

        self.explainer = None
        self.shap_values = None

    def load_data(self, data_path: str) -> pd.DataFrame:
        """Load raw data for interpretation.

        Args:
            data_path: Path to raw data CSV

        Returns:
            Loaded DataFrame
        """
        logger.info(f"Loading data from {data_path}")
        df = pd.read_csv(data_path)
        return df

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess data for model input.

        Args:
            df: Raw DataFrame

        Returns:
            Preprocessed DataFrame
        """
        df_processed = self.preprocessor_obj.preprocess(df, fit=False)
        features = self.preprocessor_obj.get_features_target(df_processed)[0]
        return features

    def create_explainer(self, X: pd.DataFrame) -> shap.Explainer:
        """Create SHAP explainer for the model.

        Args:
            X: Feature matrix to use as background data

        Returns:
            SHAP explainer
        """
        logger.info("Creating SHAP explainer")

        # Try using TreeExplainer with raw booster for XGBoost 3.x compatibility
        try:
            # Try creating explainer without background data first
            if hasattr(self.model, "get_booster"):
                # Use raw booster to avoid XGBoost 3.x compatibility issues
                booster = self.model.get_booster()
                self.explainer = shap.TreeExplainer(booster)
            else:
                self.explainer = shap.TreeExplainer(self.model, X)
        except Exception as e:
            logger.warning(
                f"TreeExplainer with booster failed: {e}, trying KernelExplainer"
            )
            try:
                # Use a simpler wrapper function for KernelExplainer
                def predict_proba_wrapper(x):
                    if hasattr(x, "values"):
                        x_df = pd.DataFrame(x, columns=X.columns)
                    else:
                        x_df = x
                    return self.model.predict_proba(x_df)

                # Use subset of data as background
                background = shap.kmeans(X, min(10, len(X)))
                self.explainer = shap.KernelExplainer(predict_proba_wrapper, background)
            except Exception as e2:
                logger.error(f"All explainer methods failed: {e2}")
                raise RuntimeError(f"Could not create SHAP explainer: {e2}")

        logger.info("SHAP explainer created successfully")
        return self.explainer

    def compute_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """Compute SHAP values for feature matrix.

        Args:
            X: Feature matrix

        Returns:
            SHAP values array
        """
        logger.info(f"Computing SHAP values for {len(X)} samples")
        self.shap_values = self.explainer.shap_values(X)
        logger.info("SHAP values computed successfully")
        return self.shap_values

    def get_feature_importance(self, mean_abs: bool = True) -> pd.DataFrame:
        """Get feature importance based on SHAP values.

        Args:
            mean_abs: If True, use mean absolute SHAP values

        Returns:
            DataFrame with feature importance
        """
        if self.shap_values is None:
            raise ValueError(
                "SHAP values not computed. Call compute_shap_values first."
            )

        # Handle different SHAP value formats
        shap_values = self.shap_values

        # Convert to numpy array for shape handling
        shap_values = np.asarray(shap_values)

        # Handle different SHAP value formats
        if isinstance(self.shap_values, list):
            # TreeExplainer returns list for multi-class
            shap_values = np.array(
                self.shap_values[1]
            )  # Use class 1 (default) for importance
        elif shap_values.ndim == 3:
            # KernelExplainer with predict_proba returns (n_samples, n_classes, n_features)
            shap_values = shap_values[:, 1, :]  # Use class 1 (default)

        # Now shap_values should be 2D: (n_samples, n_features)
        if shap_values.ndim == 1:
            shap_values = shap_values.reshape(1, -1)

        if mean_abs:
            importance = np.abs(shap_values).mean(axis=0)
        else:
            importance = shap_values.mean(axis=0)

        # Ensure importance is 1D array with correct length
        importance = np.asarray(importance).flatten()

        # Truncate or pad to match feature names length
        num_features = len(self.preprocessor_obj.feature_names)
        if len(importance) > num_features:
            importance = importance[:num_features]
        elif len(importance) < num_features:
            importance = np.pad(
                importance, (0, num_features - len(importance)), "constant"
            )

        feature_importance = pd.DataFrame(
            {"feature": self.preprocessor_obj.feature_names, "importance": importance}
        ).sort_values("importance", ascending=False)

        logger.info(
            f"Feature importance computed. Top feature: {feature_importance.iloc[0]['feature']}"
        )
        return feature_importance

    def plot_feature_importance(
        self, save_path: Optional[str] = None, top_n: int = 20
    ) -> plt.Figure:
        """Plot feature importance based on SHAP values.

        Args:
            save_path: Path to save the plot
            top_n: Number of top features to display

        Returns:
            Matplotlib figure
        """
        feature_importance = self.get_feature_importance()

        fig, ax = plt.subplots(figsize=(10, 8))
        top_features = feature_importance.head(top_n)

        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top_features)))
        ax.barh(
            top_features["feature"][::-1],
            top_features["importance"][::-1],
            color=colors,
        )

        ax.set_xlabel("Среднее |SHAP значение|", fontsize=12)
        ax.set_ylabel("Признаки", fontsize=12)
        ax.set_title(
            "Важность признаков на основе SHAP значений", fontsize=14, fontweight="bold"
        )
        ax.grid(axis="x", alpha=0.3, linestyle="--")

        plt.tight_layout()

        if save_path is None:
            save_path = self.output_dir / "feature_importance.png"

        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Feature importance plot saved to {save_path}")

        return fig

    def plot_shap_summary(
        self, X: pd.DataFrame, save_path: Optional[str] = None
    ) -> plt.Figure:
        """Plot SHAP summary plot.

        Args:
            X: Feature matrix
            save_path: Path to save the plot

        Returns:
            Matplotlib figure
        """
        plt.figure(figsize=(10, 8))

        if isinstance(self.shap_values, list):
            shap.summary_plot(
                self.shap_values[1],
                X,
                feature_names=self.preprocessor_obj.feature_names,
                show=False,
            )
        else:
            shap.summary_plot(
                self.shap_values,
                X,
                feature_names=self.preprocessor_obj.feature_names,
                show=False,
            )

        plt.tight_layout()

        if save_path is None:
            save_path = self.output_dir / "shap_summary.png"

        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"SHAP summary plot saved to {save_path}")

        return plt.gcf()

    def explain_prediction(
        self, X: pd.DataFrame, sample_idx: int = 0, save_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """Explain prediction for a single sample.

        Args:
            X: Feature matrix
            sample_idx: Index of sample to explain
            save_path: Path to save the plot

        Returns:
            Dictionary with explanation data
        """
        logger.info(f"Explaining prediction for sample {sample_idx}")

        # Get prediction
        prediction_proba = self.model.predict_proba(X.iloc[[sample_idx]])[0]
        prediction = self.model.predict(X.iloc[[sample_idx]])[0]

        # Get SHAP values for the sample - handle different formats
        if isinstance(self.shap_values, list):
            sample_shap = self.shap_values[1][sample_idx]  # Class 1 (default)
            expected_val = self.explainer.expected_value[1]
        elif len(self.shap_values.shape) == 3:
            sample_shap = self.shap_values[sample_idx, 1, :]  # Class 1 (default)
            expected_val = np.mean(prediction_proba[1])
        else:
            sample_shap = self.shap_values[sample_idx]
            expected_val = self.explainer.expected_value

        # Ensure sample_shap is 1D
        sample_shap = np.asarray(sample_shap).flatten()

        # Create waterfall plot - skip for KernelExplainer as it doesn't support waterfall
        if not isinstance(self.explainer, shap.KernelExplainer):
            try:
                plt.figure(figsize=(10, 8))
                shap.waterfall_plot(
                    shap.Explanation(
                        values=sample_shap,
                        base_values=expected_val,
                        data=X.iloc[sample_idx].values,
                        feature_names=self.preprocessor_obj.feature_names,
                    ),
                    show=False,
                )
                plt.tight_layout()

                if save_path is None:
                    save_path = (
                        self.output_dir / f"prediction_explanation_{sample_idx}.png"
                    )

                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                plt.close()
            except Exception as e:
                logger.warning(f"Could not create waterfall plot: {e}")

        # Create explanation summary
        base_val = (
            float(expected_val)
            if not isinstance(expected_val, (list, np.ndarray))
            else float(
                expected_val[1]
                if isinstance(expected_val, (list, np.ndarray))
                and len(expected_val) > 1
                else expected_val
            )
        )

        explanation = {
            "sample_idx": sample_idx,
            "prediction": int(prediction),
            "probability_default": float(prediction_proba[1]),
            "probability_good": float(prediction_proba[0]),
            "risk_level": "Высокий" if prediction_proba[1] > 0.5 else "Низкий",
            "base_value": base_val,
            "feature_contributions": [],
        }

        # Add feature contributions
        for i, feature in enumerate(self.preprocessor_obj.feature_names):
            explanation["feature_contributions"].append(
                {
                    "feature": feature,
                    "value": (
                        float(X.iloc[sample_idx, i])
                        if len(X.shape) == 2
                        else float(X.iloc[sample_idx])
                    ),
                    "shap_value": (
                        float(sample_shap[i]) if i < len(sample_shap) else 0.0
                    ),
                }
            )

        # Sort by absolute SHAP value
        explanation["feature_contributions"].sort(
            key=lambda x: abs(x["shap_value"]), reverse=True
        )

        logger.info(f"Prediction explanation generated for sample {sample_idx}")

        return explanation

    def save_explanations(
        self,
        X: pd.DataFrame,
        sample_indices: Optional[List[int]] = None,
        max_samples: int = 10,
    ) -> str:
        """Save explanations for multiple samples for UI integration.

        Args:
            X: Feature matrix
            sample_indices: Specific indices to explain. If None, use first max_samples
            max_samples: Maximum number of samples to explain

        Returns:
            Path to saved JSON file
        """
        if sample_indices is None:
            sample_indices = list(range(min(max_samples, len(X))))

        explanations = []

        for idx in sample_indices:
            explanation = self.explain_prediction(X, idx)
            explanations.append(explanation)

        # Save to JSON
        output_path = self.output_dir / "explanations.json"
        with open(output_path, "w") as f:
            json.dump(explanations, f, indent=2)

        logger.info(f"Saved {len(explanations)} explanations to {output_path}")

        return str(output_path)

    def generate_report(self, X: pd.DataFrame) -> str:
        """Generate comprehensive interpretation report.

        Args:
            X: Feature matrix

        Returns:
            Path to saved report
        """
        logger.info("Generating interpretation report")

        # Get feature importance
        feature_importance = self.get_feature_importance()

        # Create report content
        report = [
            "# Отчет по интерпретации модели\n",
            "## SHAP анализ\n",
            "Этот отчет предоставляет понимание предсказаний модели кредитного риска "
            "с использованием SHAP (SHapley Additive exPlanations) значений.\n",
            "",
            "### Важность признаков\n",
            "Следующая таблица показывает наиболее важные признаки согласно SHAP значениям:\n",
            "",
            "| Ранг | Признак | Важность |",
            "|------|---------|----------|",
        ]

        for idx, row in feature_importance.head(15).iterrows():
            report.append(f"| {idx + 1} | {row['feature']} | {row['importance']:.4f} |")

        report.append("")
        report.append("### Key Insights")

        # Add insights based on feature importance
        top_feature = feature_importance.iloc[0]["feature"]
        top_importance = feature_importance.iloc[0]["importance"]

        report.extend(
            [
                f"- Наиболее важный признак - **{top_feature}** "
                f"с важностью {top_importance:.4f}",
                "- Признаки с положительными SHAP значениями увеличивают вероятность дефолта",
                "- Признаки с отрицательными SHAP значениями уменьшают вероятность дефолта",
                "",
                "### Визуализации",
                "- `feature_importance.png`: Столбчатая диаграмма важности признаков",
                "- `shap_summary.png`: SHAP сводный график влияния признаков",
                "- `prediction_explanation_*.png`: Объяснения индивидуальных предсказаний",
                "",
                "### Данные для UI",
                "- `explanations.json`: JSON файл с подробными объяснениями для примеров",
                "",
                f"Сгенерировано: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
            ]
        )

        # Save report
        report_path = self.output_dir / "interpretation_report.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(report))

        logger.info(f"Interpretation report saved to {report_path}")

        return str(report_path)


class LIMEInterpreter:
    """Model interpreter using LIME for local explainability."""

    def __init__(
        self,
        model_path: str,
        preprocessor_path: str,
        output_dir: str = "models/interpretation",
    ):
        """Initialize LIME interpreter.

        Args:
            model_path: Path to trained model
            preprocessor_path: Path to preprocessor
            output_dir: Directory to save interpretation outputs
        """
        if not LIME_AVAILABLE:
            raise ImportError("LIME is not installed. Install with: pip install lime")

        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        from utils.preprocessing import DataPreprocessor
        self.preprocessor_obj = DataPreprocessor()
        self.preprocessor_obj.scaler = self.preprocessor["scaler"]
        self.preprocessor_obj.one_hot_encoder = self.preprocessor["one_hot_encoder"]
        self.preprocessor_obj.feature_names = self.preprocessor["feature_names"]

        self.explainer = None

    def create_explainer(self, X: pd.DataFrame) -> lime.lime_tabular.LimeTabularExplainer:
        """Create LIME explainer for the model.

        Args:
            X: Feature matrix to use as training data

        Returns:
            LIME explainer
        """
        logger.info("Creating LIME explainer")

        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X.values,
            feature_names=self.preprocessor_obj.feature_names,
            class_names=["No Default", "Default"],
            mode="classification",
        )

        logger.info("LIME explainer created successfully")
        return self.explainer

    def explain_prediction(
        self, X: pd.DataFrame, sample_idx: int = 0, num_features: int = 10
    ) -> Dict[str, Any]:
        """Explain prediction for a single sample using LIME.

        Args:
            X: Feature matrix
            sample_idx: Index of sample to explain
            num_features: Number of features to include in explanation

        Returns:
            Dictionary with LIME explanation data
        """
        logger.info(f"Explaining prediction for sample {sample_idx} with LIME")

        sample = X.iloc[sample_idx].values.reshape(1, -1)
        prediction = self.model.predict(sample)[0]
        prediction_proba = self.model.predict_proba(sample)[0]

        explanation = self.explainer.explain_instance(
            sample[0],
            self.model.predict_proba,
            num_features=num_features,
        )

        feature_contributions = []
        for feature, weight in explanation.as_list():
            feature_idx = self.preprocessor_obj.feature_names.index(feature) if feature in self.preprocessor_obj.feature_names else -1
            feature_contributions.append({
                "feature": feature,
                "weight": weight,
                "feature_idx": feature_idx,
                "value": float(X.iloc[sample_idx][feature]) if feature in X.columns else None,
            })

        result = {
            "sample_idx": sample_idx,
            "prediction": int(prediction),
            "probability_default": float(prediction_proba[1]),
            "probability_good": float(prediction_proba[0]),
            "risk_level": "Высокий" if prediction_proba[1] > 0.5 else "Низкий",
            "feature_contributions": feature_contributions,
            "local_model": explanation.local_exp,
            "intercept": explanation.intercept[1] if 1 in explanation.intercept else explanation.intercept[0],
        }

        logger.info(f"LIME explanation generated for sample {sample_idx}")
        return result

    def explain_sample_text(self, X: pd.DataFrame, sample_idx: int = 0) -> str:
        """Generate text explanation for a single sample.

        Args:
            X: Feature matrix
            sample_idx: Index of sample to explain

        Returns:
            Text explanation string
        """
        sample = X.iloc[sample_idx].values.reshape(1, -1)
        prediction_proba = self.model.predict_proba(sample)[0]

        explanation = self.explainer.explain_instance(
            sample[0],
            self.model.predict_proba,
            num_features=5,
        )

        text = f"Вероятность дефолта: {prediction_proba[1]:.2%}\n"
        text += "Основные факторы:\n"

        for feature, weight in explanation.as_list()[:5]:
            direction = "увеличивает" if weight > 0 else "уменьшает"
            text += f"- {feature} {direction} риск на {abs(weight):.4f}\n"

        return text


def main():
    """Main function to run model interpretation."""
    # Initialize interpreter
    interpreter = ModelInterpreter(
        model_path="models/inference/xgboost_class_weight_model.pkl",
        preprocessor_path="models/inference/preprocessor.pkl",
    )

    # Load and preprocess data
    df = interpreter.load_data("data/raw/credit_data_russian.csv")
    X = interpreter.preprocess_data(df)

    logger.info(f"Preprocessed data shape: {X.shape}")

    # Create explainer using training data (use all data as background)
    interpreter.create_explainer(X)

    # Compute SHAP values
    interpreter.compute_shap_values(X)

    # Generate feature importance plot
    interpreter.plot_feature_importance()

    # Generate SHAP summary plot
    interpreter.plot_shap_summary(X)

    # Explain individual predictions
    num_samples = min(5, len(X))
    for i in range(num_samples):
        interpreter.explain_prediction(X, sample_idx=i)

    # Save explanations for UI
    interpreter.save_explanations(X, max_samples=num_samples)

    # Generate comprehensive report
    interpreter.generate_report(X)

    logger.info("Model interpretation completed successfully!")


if __name__ == "__main__":
    main()
