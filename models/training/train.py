from pathlib import Path
from typing import Dict, Tuple, Any, Optional, Union, List
import logging
import sys

import numpy as np
import pandas as pd
import joblib
import yaml
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    recall_score,
    precision_score,
    f1_score,
    make_scorer,
    auc,
    average_precision_score,
)


from imblearn.pipeline import make_pipeline as make_imblearn_pipeline
import xgboost as xgb
import lightgbm as lgb

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from utils.preprocessing import DataPreprocessor
from utils.imbalance import ImbalanceHandler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    def __init__(self, config_path: Optional[str] = None):
        self.config_path: Union[str, Path] = (
            config_path
            if config_path
            else Path(__file__).parent.parent.parent / "config" / "config.yaml"
        )
        self.config = self._load_config()
        self.preprocessor = DataPreprocessor()
        self.imbalance_handler = ImbalanceHandler(random_state=self.config.get("random_state", 42))
        self.models = {}
        self.results = {}

    def _load_config(self) -> Dict:
        config_path = Path(self.config_path)
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {
                    "random_state": 42,
                    "cv_folds": 5,
                    "test_size": 0.2,
                }
        return {"random_state": 42, "cv_folds": 5, "test_size": 0.2}

    def load_and_preprocess_data(
        self,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        data_path = (
            Path(__file__).parent.parent.parent / "data" / "raw" / "credit_data_russian.csv"
        )
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found at {data_path}")

        from sklearn.model_selection import train_test_split

        df = self.preprocessor.load_data(str(data_path))
        X, y = self.preprocessor.get_features_target(df)

        test_size = self.config.get("test_size", 0.2)
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.config.get("random_state", 42),
            stratify=y,
        )

        X_train = self.preprocessor.preprocess(X_train_raw, fit=True)
        X_test = self.preprocessor.preprocess(X_test_raw, fit=False)

        X_train = pd.DataFrame(X_train, columns=X_train.columns) if not isinstance(X_train, pd.DataFrame) else X_train
        X_test = pd.DataFrame(X_test, columns=X_test.columns) if not isinstance(X_test, pd.DataFrame) else X_test
        y_train = pd.Series(y_train) if not isinstance(y_train, pd.Series) else y_train
        y_test = pd.Series(y_test) if not isinstance(y_test, pd.Series) else y_test

        logger.info(f"Data split: train={len(X_train)}, test={len(X_test)}")
        logger.info(f"Train class distribution: {dict(y_train.value_counts())}")
        logger.info(f"Test class distribution: {dict(y_test.value_counts())}")

        return X_train, X_test, y_train, y_test

    def _calculate_weight_ratio(self, y: pd.Series) -> float:
        class_counts = y.value_counts()
        if 0 not in class_counts or 1 not in class_counts:
            return 1.0
        return class_counts[0] / class_counts[1]

    def _cross_validate(
        self, model: Any, X: pd.DataFrame, y: pd.Series
    ) -> Dict[str, np.ndarray]:
        cv = StratifiedKFold(
            n_splits=self.config.get("cv_folds", 5),
            shuffle=True,
            random_state=self.config.get("random_state", 42),
        )

        def pr_auc_scorer(y_true, y_pred, **kwargs):
            return average_precision_score(y_true, y_pred)

        scoring = {
            "roc_auc": "roc_auc",
            "pr_auc": make_scorer(pr_auc_scorer),
            "recall": make_scorer(recall_score, pos_label=1),
            "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
            "f1": make_scorer(f1_score, pos_label=1),
        }

        results = cross_validate(
            model, X, y, cv=cv, scoring=scoring, return_train_score=False
        )

        return {metric: np.array(results[f"test_{metric}"]) for metric in scoring}

    def _cross_validate_with_resampling(
        self, model: Any, X: pd.DataFrame, y: pd.Series, resampler: Any
    ) -> Dict[str, np.ndarray]:
        cv = StratifiedKFold(
            n_splits=self.config.get("cv_folds", 5),
            shuffle=True,
            random_state=self.config.get("random_state", 42),
        )

        def pr_auc_scorer(y_true, y_pred, **kwargs):
            return average_precision_score(y_true, y_pred)

        scoring = {
            "roc_auc": "roc_auc",
            "pr_auc": make_scorer(pr_auc_scorer),
            "recall": make_scorer(recall_score, pos_label=1),
            "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
            "f1": make_scorer(f1_score, pos_label=1),
        }

        pipeline = make_imblearn_pipeline(resampler, model)

        results = cross_validate(
            pipeline, X, y, cv=cv, scoring=scoring, return_train_score=False
        )

        return {metric: np.array(results[f"test_{metric}"]) for metric in scoring}

    def get_classifiers(self) -> Dict[str, Dict[str, Any]]:
        random_state = self.config.get("random_state", 42)

        return {
            "xgb": {
                "model": lambda: xgb.XGBClassifier(
                    n_estimators=500, max_depth=6, learning_rate=0.1,
                    random_state=random_state, eval_metric="auc"
                ),
                "needs_pos_weight": True,
            },
            "lgb": {
                "model": lambda: lgb.LGBMClassifier(
                    n_estimators=500, max_depth=6, learning_rate=0.1,
                    random_state=random_state, is_unbalance=True, verbose=-1
                ),
                "needs_is_unbalance": True,
            },
        }

    def get_resampling_methods(self) -> Dict[str, Any]:
        random_state = self.config.get("random_state", 42)

        from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler
        from imblearn.under_sampling import RandomUnderSampler
        from imblearn.combine import SMOTEENN, SMOTETomek

        return {
            "baseline": {
                "resampler": None,
                "apply_to_cv": False,
            },
            "smote": {
                "resampler": SMOTE(
                    sampling_strategy=0.7, k_neighbors=5, random_state=random_state
                ),
                "apply_to_cv": True,
            },
            "adasyn": {
                "resampler": ADASYN(
                    sampling_strategy=0.7, n_neighbors=5, random_state=random_state
                ),
                "apply_to_cv": True,
            },
            "random_oversample": {
                "resampler": RandomOverSampler(
                    sampling_strategy="auto", random_state=random_state
                ),
                "apply_to_cv": True,
            },
            "random_undersample": {
                "resampler": RandomUnderSampler(
                    sampling_strategy="auto", random_state=random_state
                ),
                "apply_to_cv": True,
            },
            "smoteenn": {
                "resampler": SMOTEENN(
                    sampling_strategy=0.7, random_state=random_state
                ),
                "apply_to_cv": True,
            },
            "smote_tomek": {
                "resampler": SMOTETomek(
                    sampling_strategy=0.7, random_state=random_state
                ),
                "apply_to_cv": True,
            },
        }

    def train_single_model(
        self,
        model_key: str,
        model_config: Dict[str, Any],
        resampling_key: str,
        resampling_config: Dict[str, Any],
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        pos_weight: float,
    ) -> Dict[str, Any]:
        model = model_config["model"]()
        
        resampler = resampling_config["resampler"]
        
        if resampling_key == "baseline" and model_config.get("needs_pos_weight"):
            if hasattr(model, "set_params"):
                model.set_params(scale_pos_weight=pos_weight)
        elif resampling_key != "baseline" and model_config.get("needs_is_unbalance"):
            pass
        elif resampling_key != "baseline" and model_config.get("needs_class_weight"):
            pass

        if resampling_config["apply_to_cv"] and resampler is not None:
            cv_scores = self._cross_validate_with_resampling(
                model, X_train, y_train, resampler
            )
        else:
            cv_scores = self._cross_validate(model, X_train, y_train)

        if resampler is not None:
            X_resampled, y_resampled = resampler.fit_resample(X_train, y_train)
        else:
            X_resampled, y_resampled = X_train, y_train

        final_model = model_config["model"]()
        
        if resampling_key == "baseline" and model_config.get("needs_pos_weight"):
            final_model.set_params(scale_pos_weight=pos_weight)
        
        try:
            if hasattr(final_model, "fit"):
                if "xgb" in model_key:
                    final_model.fit(
                        X_resampled, y_resampled,
                        eval_set=[(X_test, y_test)],
                        verbose=False
                    )
                elif "lgb" in model_key:
                    final_model.fit(
                        X_resampled, y_resampled,
                        eval_set=[(X_test, y_test)],
                        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
                    )
                else:
                    final_model.fit(X_resampled, y_resampled)
        except Exception as e:
            logger.warning(f"Error fitting {model_key}_{resampling_key}: {e}")
            final_model.fit(X_resampled, y_resampled)

        return {
            "model": final_model,
            "model_type": model_key,
            "method": resampling_key,
            "cv_scores": cv_scores,
            "mean_auc": np.mean(cv_scores["roc_auc"]),
            "std_auc": np.std(cv_scores["roc_auc"]),
            "X_train": X_resampled,
            "y_train": y_resampled,
        }

    def train_all_models(self) -> Dict[str, Dict[str, Any]]:
        logger.info("Loading and preprocessing data...")
        X_train, X_test, y_train, y_test = self.load_and_preprocess_data()
        
        pos_weight = self._calculate_weight_ratio(y_train)
        
        logger.info(
            f"Train shape: {X_train.shape}, Test shape: {X_test.shape}, "
            f"Class distribution: {dict(y_train.value_counts())}, pos_weight: {pos_weight:.2f}"
        )

        classifiers = self.get_classifiers()
        resampling_methods = self.get_resampling_methods()
        
        total_combinations = len(classifiers) * len(resampling_methods)
        logger.info(f"\n{'='*60}")
        logger.info(f"Training {total_combinations} model combinations...")
        logger.info(f"Classifiers: {len(classifiers)}")
        logger.info(f"Resampling methods: {len(resampling_methods)}")
        logger.info(f"{'='*60}\n")

        results = {}
        counter = 0
        
        for resampling_key, resampling_config in resampling_methods.items():
            for model_key, model_config in classifiers.items():
                counter += 1
                model_name = f"{model_key}_{resampling_key}"
                
                logger.info(f"[{counter}/{total_combinations}] Training {model_name}...")
                
                try:
                    result = self.train_single_model(
                        model_key=model_key,
                        model_config=model_config,
                        resampling_key=resampling_key,
                        resampling_config=resampling_config,
                        X_train=X_train,
                        X_test=X_test,
                        y_train=y_train,
                        y_test=y_test,
                        pos_weight=pos_weight,
                    )
                    results[model_name] = result
                    logger.info(
                        f"  ROC-AUC: {result['mean_auc']:.4f} (+/- {result['std_auc']:.4f}), "
                        f"PR-AUC: {np.mean(result['cv_scores']['pr_auc']):.4f}, "
                        f"Recall: {np.mean(result['cv_scores']['recall']):.4f}, "
                        f"F1: {np.mean(result['cv_scores']['f1']):.4f}"
                    )
                except Exception as e:
                    logger.error(f"Error training {model_name}: {e}")
                    continue

        self.models = results
        return results

    def save_best_models(
        self,
        models: Dict[str, Dict[str, Any]],
        X_test: Optional[pd.DataFrame] = None,
        y_test: Optional[pd.Series] = None,
    ) -> None:
        output_dir = Path(__file__).parent.parent / "inference"
        output_dir.mkdir(parents=True, exist_ok=True)

        for name, result in models.items():
            model = result["model"]
            filepath = output_dir / f"{name}_model.pkl"
            joblib.dump(model, filepath)

        preprocessor_path = output_dir / "preprocessor.pkl"
        preprocessor_data = {
            "scaler": self.preprocessor.scaler,
            "one_hot_encoder": self.preprocessor.one_hot_encoder,
            "feature_names": self.preprocessor.feature_names,
            "numeric_features": self.preprocessor.NUMERIC_FEATURES,
            "categorical_features": self.preprocessor.CATEGORICAL_FEATURES,
            "imputation_values": getattr(self.preprocessor, 'imputation_values', {}),
            "outlier_threshold": getattr(self.preprocessor, 'outlier_threshold', 10.0),
        }
        joblib.dump(preprocessor_data, preprocessor_path)
        logger.info(f"Saved preprocessor to {preprocessor_path}")

        if X_test is not None and y_test is not None:
            test_data_path = output_dir / "test_data.pkl"
            joblib.dump({"X_test": X_test, "y_test": y_test}, test_data_path)
            logger.info(f"Saved test data to {test_data_path}")

        best_model_name = max(
            models.keys(),
            key=lambda k: models[k]["mean_auc"] if not np.isnan(models[k]["mean_auc"]) else -float("inf")
        )
        logger.info(
            f"\nBest model: {best_model_name} with ROC-AUC: {models[best_model_name]['mean_auc']:.4f}"
        )

        summary_path = output_dir / "training_summary.txt"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("Model Training Summary\n")
            f.write("=" * 60 + "\n")
            f.write(f"Total models trained: {len(models)}\n\n")
            
            for name, result in sorted(
                models.items(),
                key=lambda x: (
                    -x[1]["mean_auc"]
                    if not np.isnan(x[1]["mean_auc"])
                    else -float("inf")
                ),
            ):
                mean_auc = (
                    result["mean_auc"] if not np.isnan(result["mean_auc"]) else 0.0
                )
                f.write(f"{name}:\n")
                f.write(f"  ROC-AUC: {mean_auc:.4f} (+/- {result['std_auc']:.4f})\n")
                f.write(f"  PR-AUC: {np.mean(result['cv_scores']['pr_auc']):.4f}\n")
                f.write(f"  CV Recall: {np.mean(result['cv_scores']['recall']):.4f}\n")
                f.write(f"  CV Precision: {np.mean(result['cv_scores']['precision']):.4f}\n")
                f.write(f"  CV F1: {np.mean(result['cv_scores']['f1']):.4f}\n\n")

        logger.info(f"Saved training summary to {summary_path}")

    def get_feature_importance(self, model_name: str) -> pd.DataFrame:
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Train models first.")

        model = self.models[model_name]["model"]
        if hasattr(model, "feature_importances_"):
            return pd.DataFrame(
                {
                    "feature": self.preprocessor.feature_names,
                    "importance": model.feature_importances_,
                }
            ).sort_values("importance", ascending=False)
        return pd.DataFrame()


def main():
    trainer = ModelTrainer()
    X_train, X_test, y_train, y_test = trainer.load_and_preprocess_data()
    models = trainer.train_all_models()
    trainer.save_best_models(models, X_test, y_test)

    logger.info("\nTraining completed successfully!")
    logger.info(f"Total models trained: {len(models)}")


if __name__ == "__main__":
    main()
