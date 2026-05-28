import sys
import logging
from pathlib import Path
from typing import Dict, Tuple, Any, Optional

import numpy as np
import pandas as pd
import joblib
import yaml
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    recall_score,
    precision_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    matthews_corrcoef,
)
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.calibration import calibration_curve

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from utils.preprocessing import DataPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or str(
            Path(__file__).parent.parent.parent / "config" / "config.yaml"
        )
        self.config = self._load_config()
        self.preprocessor = DataPreprocessor()
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict[str, Any]] = {}
        self.X_test: Optional[pd.DataFrame] = None
        self.y_test: Optional[pd.Series] = None
        self.X_train: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None

    def train_test_split_data(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split data into train and test sets.
        
        Note: This method is for ModelEvaluator testing purposes only.
        In production, evaluate.py should load test data from test_data.pkl (no data leakage).
        """
        from sklearn.model_selection import train_test_split as tts
        X_train, X_test, y_train, y_test = tts(X, y, test_size=test_size, random_state=random_state, stratify=y)
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        return X_train, X_test, y_train, y_test

    def _load_config(self) -> Dict:
        config_path = Path(self.config_path)
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        return {"random_state": 42, "test_size": 0.2}

    def load_data_and_preprocess(self) -> Tuple[pd.DataFrame, pd.Series]:
        test_data_path = Path(__file__).parent.parent / "inference" / "test_data.pkl"

        if not test_data_path.exists():
            raise FileNotFoundError(
                f"test_data.pkl not found at {test_data_path}. "
                "Please run train.py first to generate test data. "
                "Using train_test_split in evaluate.py is FORBIDDEN due to data leakage prevention."
            )

        logger.info(f"Loading saved test data from {test_data_path}")
        self.X_test, self.y_test = self.load_test_data()
        logger.info(f"Loaded test data: {len(self.X_test)} samples")

        data_path = (
            Path(__file__).parent.parent.parent / "data" / "raw" / "credit_data_russian.csv"
        )
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found at {data_path}")

        df = self.preprocessor.load_data(str(data_path))
        df = self.preprocessor.preprocess(df, fit=True)
        X, y = self.preprocessor.get_features_target(df)
        self.X_train = X
        self.y_train = y
        return X, y

    def load_test_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Load saved test data from test_data.pkl.

        Returns:
            Tuple of (X_test, y_test)

        Raises:
            FileNotFoundError: If test_data.pkl does not exist
        """
        test_data_path = Path(__file__).parent.parent / "inference" / "test_data.pkl"
        if not test_data_path.exists():
            raise FileNotFoundError(
                f"test_data.pkl not found at {test_data_path}. "
                "Please run train.py first to generate test data."
            )
        test_data = joblib.load(test_data_path)
        return test_data["X_test"], test_data["y_test"]

    def load_models(self) -> None:
        models_dir = Path(__file__).parent.parent / "inference"

        model_files = [
            "xgb_baseline_model.pkl",
            "lgb_baseline_model.pkl",
            "xgb_smote_model.pkl",
            "lgb_smote_model.pkl",
            "xgb_adasyn_model.pkl",
            "lgb_adasyn_model.pkl",
            "xgb_random_oversample_model.pkl",
            "lgb_random_oversample_model.pkl",
            "xgb_random_undersample_model.pkl",
            "lgb_random_undersample_model.pkl",
            "xgb_smoteenn_model.pkl",
            "lgb_smoteenn_model.pkl",
            "xgb_smote_tomek_model.pkl",
            "lgb_smote_tomek_model.pkl",
        ]

        for model_file in model_files:
            model_path = models_dir / model_file
            if model_path.exists():
                model_name = model_file.replace("_model.pkl", "")
                self.models[model_name] = joblib.load(model_path)
                logger.info(f"Loaded model: {model_name}")
            else:
                logger.warning(f"Model file not found: {model_path}")

        if not self.models:
            raise FileNotFoundError("No model files found in inference directory")

    def evaluate_model(
        self, model_name: str, model: Any, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate a single model and compute all relevant metrics.

        This method calculates both standard classification metrics (ROC-AUC, PR-AUC,
        Recall, Precision, F1) and specialized metrics for imbalanced datasets
        (MCC - Matthews Correlation Coefficient, Brier Score for probability calibration).

        Args:
            model_name: Name identifier for the model
            model: Trained sklearn-compatible model with predict/predict_proba methods
            X_test: Test feature matrix
            y_test: True labels for test set

        Returns:
            Dictionary containing all computed metrics including:
            - roc_auc: Area under ROC curve
            - pr_auc: Area under Precision-Recall curve
            - recall: True positive rate (sensitivity to defaults)
            - precision: Positive predictive value
            - f1: Harmonic mean of precision and recall
            - brier_score: Mean squared error of predicted probabilities
            - mcc: Matthews Correlation Coefficient (-1 to 1)
            - optimal_threshold: Dictionary with F1 and Recall optimized thresholds
            - confusion_matrix: 2x2 confusion matrix
            - y_pred: Binary predictions
            - y_pred_proba: Predicted probabilities
        """
        logger.info(f"Evaluating model: {model_name}")

        # Generate predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        # Calculate comprehensive metrics
        metrics = {
            "model_name": model_name,
            "roc_auc": roc_auc_score(y_test, y_pred_proba),
            "pr_auc": average_precision_score(y_test, y_pred_proba),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "brier_score": np.mean((y_pred_proba - y_test) ** 2),
            "mcc": matthews_corrcoef(y_test, y_pred),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "y_pred": y_pred,
            "y_pred_proba": y_pred_proba,
        }

        # Find optimal classification thresholds
        metrics["optimal_threshold"] = self._find_optimal_threshold(
            y_test, y_pred_proba
        )

        return metrics

    def _find_optimal_threshold(
        self, y_true: pd.Series, y_pred_proba: np.ndarray
    ) -> Dict[str, float]:
        """
        Find optimal classification thresholds for F1 and Recall maximization.

        In credit scoring, the default threshold of 0.5 is often suboptimal due to
        class imbalance. This method analyzes the precision-recall trade-off across
        different thresholds to find optimal operating points.

        Args:
            y_true: True binary labels
            y_pred_proba: Predicted probabilities for positive class

        Returns:
            Dictionary with optimal thresholds:
            - f1_threshold: Threshold maximizing F1-score
            - f1_score: Maximum F1-score achieved
            - recall_threshold: Threshold maximizing Recall
            - recall_value: Maximum Recall achieved
        """
        # Compute precision-recall curve for all thresholds
        precision_vals, recall_vals, thresholds = precision_recall_curve(
            y_true, y_pred_proba
        )

        # Calculate F1-score for each threshold
        # F1 = 2 * (precision * recall) / (precision + recall)
        f1_scores = np.where(
            (precision_vals + recall_vals) > 0,
            2 * precision_vals * recall_vals / (precision_vals + recall_vals),
            0,
        )

        # Find indices of optimal thresholds
        # Note: precision_recall_curve returns n+1 points for n thresholds
        # We exclude the last point as it doesn't have a corresponding threshold
        best_f1_idx = np.argmax(f1_scores[:-1])
        best_recall_idx = np.argmax(recall_vals[:-1])

        optimal_thresholds = {
            "f1_threshold": float(thresholds[best_f1_idx]),
            "f1_score": float(f1_scores[best_f1_idx]),
            "recall_threshold": float(thresholds[best_recall_idx]),
            "recall_value": float(recall_vals[best_recall_idx]),
        }

        return optimal_thresholds

    def evaluate_all_models(self) -> Dict[str, Any]:
        logger.info("Evaluating all models on test set...")

        if self.X_test is None or self.y_test is None:
            raise ValueError(
                "X_test and y_test must be set before evaluating models. Call load_test_data first."
            )

        for model_name, model in self.models.items():
            try:
                self.results[model_name] = self.evaluate_model(
                    model_name, model, self.X_test, self.y_test
                )

                logger.info(
                    f"{model_name}: ROC-AUC={self.results[model_name]['roc_auc']:.4f}, "
                    f"PR-AUC={self.results[model_name]['pr_auc']:.4f}, "
                    f"Recall={self.results[model_name]['recall']:.4f}, "
                    f"Precision={self.results[model_name]['precision']:.4f}, "
                    f"F1={self.results[model_name]['f1']:.4f}, "
                    f"Brier={self.results[model_name]['brier_score']:.4f}, "
                    f"MCC={self.results[model_name]['mcc']:.4f}"
                )
            except Exception as e:
                logger.warning(f"Failed to evaluate model {model_name}: {e}")
                continue

        return self.results

    def create_visualizations(self) -> None:
        output_dir = Path(__file__).parent.parent / "evaluation"
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Creating visualizations...")

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        ax1 = axes[0, 0]
        metrics_comparison = {
            name: {
                "ROC-AUC": res["roc_auc"],
                "PR-AUC": res["pr_auc"],
                "Полнота": res["recall"],
                "Точность": res["precision"],
                "F1": res["f1"],
            }
            for name, res in self.results.items()
        }
        df_metrics = pd.DataFrame(metrics_comparison).T
        df_metrics.plot(kind="bar", ax=ax1, width=0.8)
        ax1.set_title("Сравнение моделей", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Модель")
        ax1.set_ylabel("Оценка")
        ax1.set_ylim(0, 1)
        ax1.legend(loc="upper right", fontsize=8)
        ax1.tick_params(axis="x", rotation=45)
        ax1.grid(axis="y", alpha=0.3)

        ax2 = axes[0, 1]
        colors = plt.colormaps["tab10"](np.linspace(0, 1, len(self.results)))
        for idx, (name, res) in enumerate(self.results.items()):
            fpr, tpr, _ = roc_curve(self.y_test, res["y_pred_proba"])
            label = f"{name} (AUC={res['roc_auc']:.3f})"
            ax2.plot(fpr, tpr, label=label, color=colors[idx])
        ax2.plot([0, 1], [0, 1], "k--", label="Случайный классификатор")
        ax2.set_title("ROC-кривые", fontsize=12, fontweight="bold")
        ax2.set_xlabel("False Positive Rate (FPR)")
        ax2.set_ylabel("True Positive Rate (TPR)")
        ax2.legend(loc="lower right", fontsize=7)
        ax2.grid(alpha=0.3)

        ax3 = axes[1, 0]
        for idx, (name, res) in enumerate(self.results.items()):
            precision, recall, _ = precision_recall_curve(
                self.y_test, res["y_pred_proba"]
            )
            label = f"{name} (AUC={res['pr_auc']:.3f})"
            ax3.plot(recall, precision, label=label, color=colors[idx])
        ax3.set_title("Precision-Recall кривые", fontsize=12, fontweight="bold")
        ax3.set_xlabel("Полнота (Recall)")
        ax3.set_ylabel("Точность (Precision)")
        ax3.legend(loc="lower left", fontsize=7)
        ax3.grid(alpha=0.3)

        ax4 = axes[1, 1]
        roc_aucs = [res["roc_auc"] for res in self.results.values()]
        model_names = list(self.results.keys())
        bars = ax4.barh(model_names, roc_aucs, color=colors)
        ax4.set_title("ROC-AUC по моделям", fontsize=12, fontweight="bold")
        ax4.set_ylabel("ROC-AUC")
        ax4.set_xlim(0, 1)
        for bar, score in zip(bars, roc_aucs):
            y_pos = bar.get_y() + bar.get_height() / 2
            ax4.text(score + 0.02, y_pos, f"{score:.4f}", va="center", fontsize=9)
        ax4.grid(axis="x", alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / "model_comparison.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved model comparison to {output_dir / 'model_comparison.png'}")

        self._create_confusion_matrices(output_dir)
        self._create_feature_importance_plot(output_dir)
        self._create_calibration_curve(output_dir)

    def _create_confusion_matrices(self, output_dir: Path) -> None:
        n_models = len(self.results)
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()

        for idx, (name, res) in enumerate(self.results.items()):
            cm = res["confusion_matrix"]
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm, display_labels=["Нет дефолта", "Дефолт"]
            )
            disp.plot(ax=axes[idx], cmap="Blues", values_format="d")
            axes[idx].set_title(f"{name}", fontsize=10, fontweight="bold")

        for idx in range(n_models, len(axes)):
            axes[idx].axis("off")

        plt.suptitle(
            "Матрицы ошибок по моделям", fontsize=14, fontweight="bold", y=1.02
        )
        plt.tight_layout()
        plt.savefig(output_dir / "confusion_matrices.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(
            f"Saved confusion matrices to {output_dir / 'confusion_matrices.png'}"
        )

    def _create_calibration_curve(self, output_dir: Path) -> None:
        """
        Create calibration curve plot for probability calibration analysis.

        Calibration curves (reliability diagrams) show the relationship between
        predicted probabilities and actual observed frequencies. A well-calibrated
        model should have points lying on the diagonal line.

        In credit scoring, probability calibration is crucial because:
        - Predicted probabilities are used for risk-based pricing
        - Regulatory requirements often demand calibrated risk estimates
        - Portfolio-level risk aggregation requires reliable probabilities

        The Brier Score quantifies calibration quality:
        - 0.0 = perfect calibration
        - 0.25 = random guessing for balanced dataset
        - Lower values indicate better calibration

        Args:
            output_dir: Directory path where the plot will be saved
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        colors = plt.colormaps["tab10"](np.linspace(0, 1, len(self.results)))

        # Plot calibration curve for each model
        for idx, (name, res) in enumerate(self.results.items()):
            # Compute calibration curve with 10 uniform bins
            fraction_of_positives, mean_predicted_value = calibration_curve(
                self.y_test, res["y_pred_proba"], n_bins=10, strategy="uniform"
            )
            ax.plot(
                mean_predicted_value,
                fraction_of_positives,
                "s-",
                label=name,
                color=colors[idx],
            )

        # Add perfectly calibrated reference line
        ax.plot([0, 1], [0, 1], "k--", label="Идеальная калибровка")

        ax.set_xlabel("Среднее предсказанное значение")
        ax.set_ylabel("Доля положительных")
        ax.set_title(
            "Кривые калибровки (Диаграмма надёжности)", fontsize=12, fontweight="bold"
        )
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)

        plt.tight_layout()
        plt.savefig(output_dir / "calibration_curves.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(
            f"Saved calibration curves to {output_dir / 'calibration_curves.png'}"
        )

    def _create_feature_importance_plot(self, output_dir: Path) -> None:
        if not self.models:
            logger.warning("No models loaded for feature importance")
            return

        best_model_name = self.select_best_model()
        best_model = self.models.get(best_model_name)

        if best_model is None or not hasattr(best_model, "feature_importances_"):
            logger.warning("Best model does not have feature importances")
            return

        feature_names = self.preprocessor.feature_names
        importances = best_model.feature_importances_

        importance_df = pd.DataFrame(
            {"feature": feature_names, "importance": importances}
        ).sort_values("importance", ascending=True)

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(
            importance_df["feature"], importance_df["importance"], color="steelblue"
        )
        title = f"Важность признаков ({best_model_name})"
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel("Важность")
        ax.grid(axis="x", alpha=0.3)

        for bar, imp in zip(bars, importance_df["importance"]):
            y_pos = bar.get_y() + bar.get_height() / 2
            ax.text(imp + 0.005, y_pos, f"{imp:.4f}", va="center", fontsize=9)

        plt.tight_layout()
        plt.savefig(output_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(
            f"Saved feature importance to {output_dir / 'feature_importance.png'}"
        )

    def select_best_model(self) -> str:
        if not self.results:
            raise ValueError("No evaluation results available")

        def score_model(name: str) -> float:
            res = self.results[name]
            roc_auc = res["roc_auc"]
            recall = res["recall"]
            f1 = res["f1"]

            if np.isnan(roc_auc):
                return 0.0

            weighted_score = 0.4 * roc_auc + 0.35 * recall + 0.25 * f1
            return weighted_score

        best_model = max(self.results.keys(), key=score_model)
        logger.info(f"Best model selected: {best_model}")

        return best_model

    def generate_report(self) -> str:
        best_model_name = self.select_best_model()

        if self.X_test is None or self.y_test is None:
            raise ValueError(
                "X_test and y_test must be set before generating report. Call load_test_data first."
            )

        test_size = len(self.X_test)
        class_dist = dict(self.y_test.value_counts())
        class_counts = self.y_test.value_counts()
        if 1 in class_counts and class_counts[1] > 0:
            imbalance_ratio = class_counts[0] / class_counts[1]
        else:
            imbalance_ratio = float("inf")
            logger.warning(
                "No defaults (class 1) in test set, imbalance ratio set to infinity"
            )

        report_lines = [
            "# Отчет по оценке моделей",
            "=" * 60,
            "",
            "## Информация о тестовой выборке",
            f"- Размер тестовой выборки: {test_size} записей",
            f"- Распределение классов: {class_dist}",
            f"- Степень дисбаланса: {imbalance_ratio:.2f}",
            "",
            "## Сравнение моделей",
            "",
        ]

        sorted_results = sorted(
            self.results.items(),
            key=lambda x: x[1]["roc_auc"] if not np.isnan(x[1]["roc_auc"]) else 0,
            reverse=True,
        )

        for rank, (name, res) in enumerate(sorted_results, 1):
            report_lines.append(f"### {rank}. {name}")
            report_lines.append(f"- **ROC-AUC**: {res['roc_auc']:.4f}")
            report_lines.append(f"- **PR-AUC**: {res['pr_auc']:.4f}")
            report_lines.append(f"- **Recall**: {res['recall']:.4f}")
            report_lines.append(f"- **Precision**: {res['precision']:.4f}")
            report_lines.append(f"- **F1-Score**: {res['f1']:.4f}")
            report_lines.append(f"- **Brier Score**: {res['brier_score']:.4f}")
            report_lines.append(f"- **MCC**: {res['mcc']:.4f}")
            report_lines.append("")
            report_lines.append("**Оптимальные пороги:**")
            opt_thresh = res["optimal_threshold"]
            report_lines.append(
                f"- Оптимизированный по F1: {opt_thresh['f1_threshold']:.3f} (F1={opt_thresh['f1_score']:.4f})"
            )
            report_lines.append(
                f"- Оптимизированный по Recall: {opt_thresh['recall_threshold']:.3f} (Recall={opt_thresh['recall_value']:.4f})"
            )
            report_lines.append("")
            report_lines.append("**Матрица ошибок:**")
            cm = res["confusion_matrix"]
            report_lines.append(
                f"- Истинно отрицательные: {cm[0,0]}, Ложно положительные: {cm[0,1]}"
            )
            report_lines.append(
                f"- Ложно отрицательные: {cm[1,0]}, Истинно положительные: {cm[1,1]}"
            )
            report_lines.append("")

        report_lines.extend(
            [
                "## Выбор лучшей модели",
                "",
                f"**Выбрана: {best_model_name}**",
                "",
                "Критерии выбора:",
                "- Основной: ROC-AUC (общая дискриминативная способность)",
                "- Вторичный: Recall (способность обнаруживать дефолты)",
                "- Третичный: F1-Score (баланс между точностью и полнотой)",
                "",
                "## Сравнение методов обработки дисбаланса",
                "",
                "### Базовый (без обработки дисбаланса)",
            ]
        )

        baseline_models = [n for n in self.results.keys() if "baseline" in n]
        for name in baseline_models:
            res = self.results[name]
            line = f"- {name}: ROC-AUC={res['roc_auc']:.4f}, Recall={res['recall']:.4f}"
            report_lines.append(line)

        report_lines.extend(["", "### Class Weight (встроенное взвешивание)"])

        class_weight_models = [n for n in self.results.keys() if "class_weight" in n]
        for name in class_weight_models:
            res = self.results[name]
            line = f"- {name}: ROC-AUC={res['roc_auc']:.4f}, Recall={res['recall']:.4f}"
            report_lines.append(line)

        report_lines.extend(["", "### SMOTE (Синтетическая передискретизация)"])

        smote_models = [n for n in self.results.keys() if "smote" in n]
        for name in smote_models:
            res = self.results[name]
            line = f"- {name}: ROC-AUC={res['roc_auc']:.4f}, Recall={res['recall']:.4f}"
            report_lines.append(line)

        report_lines.extend(["", "### ADASYN (Адаптивная синтетическая выборка)"])

        adasyn_models = [n for n in self.results.keys() if "adasyn" in n]
        for name in adasyn_models:
            res = self.results[name]
            line = f"- {name}: ROC-AUC={res['roc_auc']:.4f}, Recall={res['recall']:.4f}"
            report_lines.append(line)

        report_lines.extend(
            [
                "",
                "## Рекомендации",
                "",
                "- Для кредитного скоринга **критически важен Recall** для минимизации пропущенных дефолтов",
                "- PR-AUC важен для несбалансированных данных (более информативен, чем ROC-AUC)",
                "- Рекомендуется настройка порога для оптимизации баланса precision-recall",
                "",
                "## Визуализации",
                "",
                "- `model_comparison.png`: Столбчатая диаграмма всех метрик",
                "- `roc_curves.png`: ROC-кривые для всех моделей",
                "- `pr_curves.png`: Precision-Recall кривые для всех моделей",
                "- `confusion_matrices.png`: Матрицы ошибок для всех моделей",
                "- `feature_importance.png`: Важность признаков для лучшей модели",
            ]
        )

        return "\n".join(report_lines)

    def save_results(self) -> None:
        output_dir = Path(__file__).parent.parent / "evaluation"
        output_dir.mkdir(parents=True, exist_ok=True)

        report = self.generate_report()
        report_path = output_dir / "evaluation_report.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        logger.info(f"Saved evaluation report to {report_path}")

        metrics_data = []
        for name, res in self.results.items():
            row = {
                "model": name,
                "roc_auc": res["roc_auc"],
                "pr_auc": res["pr_auc"],
                "recall": res["recall"],
                "precision": res["precision"],
                "f1": res["f1"],
                "brier_score": res["brier_score"],
                "mcc": res["mcc"],
                "f1_threshold": res["optimal_threshold"]["f1_threshold"],
                "recall_threshold": res["optimal_threshold"]["recall_threshold"],
            }
            cm = res["confusion_matrix"]
            row["tn"] = cm[0, 0]
            row["fp"] = cm[0, 1]
            row["fn"] = cm[1, 0]
            row["tp"] = cm[1, 1]
            metrics_data.append(row)

        metrics_df = pd.DataFrame(metrics_data)
        metrics_path = output_dir / "metrics.csv"
        metrics_df.to_csv(metrics_path, index=False)
        logger.info(f"Saved metrics to {metrics_path}")

        best_model_name = self.select_best_model()
        best_info_path = output_dir / "best_model.txt"
        best_metrics = self.results[best_model_name]
        opt_thresh = best_metrics["optimal_threshold"]
        with open(best_info_path, "w") as f:
            f.write(f"Best Model: {best_model_name}\n")
            f.write(f"ROC-AUC: {best_metrics['roc_auc']:.4f}\n")
            f.write(f"PR-AUC: {best_metrics['pr_auc']:.4f}\n")
            f.write(f"Recall: {best_metrics['recall']:.4f}\n")
            f.write(f"Precision: {best_metrics['precision']:.4f}\n")
            f.write(f"F1-Score: {best_metrics['f1']:.4f}\n")
            f.write(f"Brier Score: {best_metrics['brier_score']:.4f}\n")
            f.write(f"MCC: {best_metrics['mcc']:.4f}\n")
            f.write(f"Optimal F1 Threshold: {opt_thresh['f1_threshold']:.4f}\n")
            f.write(f"Optimal Recall Threshold: {opt_thresh['recall_threshold']:.4f}\n")
        logger.info(f"Saved best model info to {best_info_path}")

    def run_full_evaluation(self) -> Dict[str, Any]:
        logger.info("Starting full model evaluation...")

        self.load_data_and_preprocess()
        self.load_models()
        self.evaluate_all_models()
        self.create_visualizations()
        self.save_results()

        best_model_name = self.select_best_model()
        logger.info(f"\nEvaluation complete! Best model: {best_model_name}")

        return {
            "results": self.results,
            "best_model": best_model_name,
            "best_metrics": self.results[best_model_name],
        }


def main():
    evaluator = ModelEvaluator()
    results = evaluator.run_full_evaluation()

    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\nBest Model: {results['best_model']}")
    print(f"ROC-AUC: {results['best_metrics']['roc_auc']:.4f}")
    print(f"PR-AUC: {results['best_metrics']['pr_auc']:.4f}")
    print(f"Recall: {results['best_metrics']['recall']:.4f}")
    print(f"Precision: {results['best_metrics']['precision']:.4f}")
    print(f"F1-Score: {results['best_metrics']['f1']:.4f}")


if __name__ == "__main__":
    main()
