"""Scoring service for credit risk prediction and interpretation."""

import logging
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import yaml

from utils.preprocessing import DataPreprocessor

logger = logging.getLogger(__name__)


class ScoringService:
    """Service for credit scoring prediction and interpretation."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        preprocessor_path: Optional[str] = None,
        config_path: str = "config/config.yaml",
    ):
        """Initialize scoring service.

        Args:
            model_path: Path to trained model. If None, loads from config.
            preprocessor_path: Path to preprocessor. If None, loads from config.
            config_path: Path to configuration file.
        """
        if not Path(config_path).is_absolute():
            project_root = Path(__file__).parent.parent.parent
            config_path = str(project_root / config_path)

        self.config: Dict[str, Any] = self._load_config(config_path)
        self.model: Any = None
        self.default_region: str = self.config.get("preprocessing", {}).get(
            "default_region", "ДРУГИЕ_РЕГИОНЫ"
        )
        self.preprocessor: DataPreprocessor = DataPreprocessor(
            default_region=self.default_region
        )
        self.feature_names: Optional[List[str]] = None

        self._project_root = Path(__file__).parent.parent.parent

        if model_path is None:
            model_path = self._get_best_model_path()

        if preprocessor_path is None:
            models_dir = Path(self.config["paths"]["models"])
            if not models_dir.is_absolute():
                models_dir = self._project_root / models_dir
            preprocessor_path = str(models_dir / "preprocessor.pkl")

        self.model_path = model_path
        self.preprocessor_path = preprocessor_path

        self._load_model()
        self._load_preprocessor()

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file.

        Args:
            config_path: Path to config file.

        Returns:
            Configuration dictionary.
        """
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _get_best_model_path(self) -> str:
        """Get path to best performing model.

        Returns:
            Path to model file.
        """
        models_dir = Path(self.config["paths"]["models"])
        if not models_dir.is_absolute():
            models_dir = self._project_root / models_dir

        # Try to find xgboost_class_weight model first (best performer)
        best_model = models_dir / "xgboost_class_weight_model.pkl"
        if best_model.exists():
            return str(best_model)

        # Fallback to lightgbm_class_weight
        best_model = models_dir / "lightgbm_class_weight_model.pkl"
        if best_model.exists():
            return str(best_model)

        # Fallback to any available model
        available_models = list(models_dir.glob("*_model.pkl"))
        if available_models:
            return str(available_models[0])

        raise FileNotFoundError(f"No model files found in {models_dir}")

    def _load_model(self) -> None:
        """Load trained model from disk."""
        logger.info(f"Loading model from {self.model_path}")
        try:
            self.model = joblib.load(self.model_path)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def _load_preprocessor(self) -> None:
        """Load preprocessor and reconstruct DataPreprocessor object."""
        logger.info(f"Loading preprocessor from {self.preprocessor_path}")
        try:
            preprocessor_data = joblib.load(self.preprocessor_path)

            self.preprocessor = DataPreprocessor(default_region=self.default_region)
            self.preprocessor.scaler = preprocessor_data["scaler"]
            self.preprocessor.one_hot_encoder = preprocessor_data["one_hot_encoder"]
            self.preprocessor.feature_names = preprocessor_data["feature_names"]
            self.preprocessor._numeric_features = preprocessor_data["numeric_features"]
            self.preprocessor._categorical_features = preprocessor_data["categorical_features"]
            self.preprocessor.imputation_values = preprocessor_data.get("imputation_values", {})
            self.preprocessor.outlier_threshold = preprocessor_data.get("outlier_threshold", 10.0)
            self.preprocessor.default_region = preprocessor_data.get("default_region", self.default_region)

            self.feature_names = self.preprocessor.feature_names
            if self.feature_names is not None:
                logger.info(f"Preprocessor loaded with {len(self.feature_names)} features")
            else:
                logger.warning("Feature names is None after loading preprocessor")
            logger.info(f"Imputation values: {self.preprocessor.imputation_values}")
        except Exception as e:
            logger.error(f"Failed to load preprocessor: {e}")
            raise

    def _prepare_input_data(self, client_data: Dict[str, Any]) -> pd.DataFrame:
        """Prepare input data for prediction.

        Args:
            client_data: Dictionary with client features (raw categorical values).

        Returns:
            DataFrame with prepared features matching model requirements.
        """
        df = pd.DataFrame([client_data.copy()])

        if "region" not in df.columns or df["region"].isna().any():
            df["region"] = self.default_region
            logger.info(f"Using default region: {self.default_region}")

        if self.preprocessor is None:
            raise ValueError("Preprocessor not loaded")

        categorical_encoded = []
        if self.preprocessor.one_hot_encoder is not None:
            try:
                categorical_encoded = list(
                    self.preprocessor.one_hot_encoder.get_feature_names_out(
                        self.preprocessor.CATEGORICAL_FEATURES
                    )
                )
            except Exception as e:
                logger.warning(f"Could not get encoded feature names: {e}")

        expected_features = self.preprocessor.NUMERIC_FEATURES + categorical_encoded

        missing_required = [
            f
            for f in expected_features
            if f not in df.columns and f not in self.preprocessor.CATEGORICAL_FEATURES
        ]
        if missing_required:
            logger.warning(f"Missing required features: {missing_required}")

        df = self._convert_russian_to_english(df)

        return df

    def _convert_russian_to_english(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert Russian categorical values to English for model prediction.

        Args:
            df: DataFrame with Russian categorical values.

        Returns:
            DataFrame with English categorical values.
        """
        df_converted = df.copy()
        
        russian_to_english = {
            "person_home_ownership": {
                "Собственное": "OWN",
                "Аренда": "RENT",
                "Ипотека": "MORTGAGE",
                "Другое": "OTHER",
            },
            "loan_intent": {
                "Образование": "EDUCATION",
                "Медицина": "MEDICAL",
                "Бизнес": "VENTURE",
                "Рефинансирование": "DEBTCONSOLIDATION",
                "Личные нужды": "PERSONAL",
                "Ремонт жилья": "HOMEIMPROVEMENT",
            },
            "cb_person_default_on_file": {
                "Нет": "N",
                "Да": "Y",
            },
            "region": {
                "МОСКВА": "MOSCOW",
                "САНКТ-ПЕТЕРБУРГ": "ST_PETERSBURG",
                "МОСКОВСКАЯ_ОБЛАСТЬ": "MOSCOW_OBLAST",
                "НОВОСИБИРСК": "NOVOSIBIRSK",
                "ЕКАТЕРИНБУРГ": "EKATERINBURG",
                "КАЗАНЬ": "KAZAN",
                "НИЖНИЙ_НОВГОРОД": "NIZHNY_NOVGOROD",
                "ЧЕЛЯБИНСК": "CHELYABINSK",
                "ОМСК": "OMSK",
                "САМАРА": "SAMARA",
                "КРАСНОДАР": "KRASNODAR",
                "УРАЛ": "URAL_REGION",
                "СИБИРЬ": "SIBERIA",
                "ДАЛЬНИЙ_ВОСТОК": "FAR_EAST",
                "ДРУГИЕ_РЕГИОНЫ": "OTHER_REGIONS",
            },
        }

        for feature, mapping in russian_to_english.items():
            if feature in df_converted.columns:
                df_converted[feature] = df_converted[feature].map(
                    lambda x: mapping.get(x, x) if pd.notna(x) else x
                )
                logger.info(f"Converted {feature} from Russian to English")

        return df_converted

    def _preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess data using loaded preprocessor.

        Args:
            df: Input DataFrame.

        Returns:
            Preprocessed DataFrame.
        """
        df_cleaned = self.preprocessor.clean_data(df, fit=False)
        df_encoded = self.preprocessor.encode_categorical(df_cleaned, fit=False)
        df_scaled = self.preprocessor.scale_numeric(df_encoded, fit=False)

        return df_scaled

    def predict(self, client_data: Dict[str, Any]) -> Dict[str, Any]:
        """Make prediction for a client.

        Args:
            client_data: Dictionary with client features.

        Returns:
            Dictionary with prediction results.
        """
        df = self._prepare_input_data(client_data)
        df_processed = self._preprocess_data(df)

        prediction_proba = self.model.predict_proba(df_processed.values)[0]
        prediction = self.model.predict(df_processed.values)[0]

        probability_default = float(prediction_proba[1])
        risk_level = self._calculate_risk_level(probability_default)
        decision = self._make_decision(probability_default)

        return {
            "prediction": int(prediction),
            "probability_default": probability_default,
            "probability_good": float(prediction_proba[0]),
            "risk_level": risk_level,
            "credit_decision": decision,
        }

    def _calculate_risk_level(self, probability: float) -> str:
        """Calculate risk level based on probability.

        Args:
            probability: Probability of default.

        Returns:
            Risk level string (high/medium/low).
        """
        thresholds = self.config["scoring"]["risk_thresholds"]

        if probability >= thresholds["high"]:
            return "high"
        elif probability >= thresholds["medium"]:
            return "medium"
        else:
            return "low"

    def _make_decision(self, probability: float) -> str:
        """Make credit decision based on probability.

        Args:
            probability: Probability of default.

        Returns:
            Decision string (approved/rejected).
        """
        threshold = self.config["scoring"]["credit_decision_threshold"]

        if probability <= threshold:
            return "approved"
        else:
            return "rejected"

    @staticmethod
    def calculate_loan_percent_income(loan_amnt: float, person_income: float) -> float:
        """Calculate loan amount as percentage of income for display.

        Args:
            loan_amnt: Loan amount requested.
            person_income: Annual income.

        Returns:
            Loan percent of income (0-100 scale).
        """
        if person_income == 0:
            return 0.0
        return (loan_amnt / person_income) * 100

    def _get_booster(self) -> Any:
        """Get the underlying booster object from the model.

        Returns:
            XGBoost Booster or LightGBM Booster, or None.
        """
        if hasattr(self.model, "get_booster"):
            return self.model.get_booster()
        return None

    @staticmethod
    def _get_base_feature_name(feature: str) -> str:
        """Extract base feature name from OHE or numeric feature name.

        Args:
            feature: Raw feature name (e.g. 'person_home_ownership_RENT').

        Returns:
            User-friendly base feature name (e.g. 'Тип жилья').
        """
        feature_display_names = {
            "person_age": "Возраст",
            "person_income": "Доход",
            "person_emp_length": "Стаж работы",
            "loan_amnt": "Сумма кредита",
            "loan_int_rate": "Процентная ставка",
            "cb_person_cred_hist_length": "Кредитная история (лет)",
            "person_home_ownership": "Тип жилья",
            "loan_intent": "Цель кредита",
            "loan_grade": "Кредитный рейтинг",
            "cb_person_default_on_file": "Дефолты в истории",
            "region": "Регион",
        }
        # Check if it's an OHE feature
        for base_key in feature_display_names:
            if feature.startswith(base_key + "_") or feature == base_key:
                return feature_display_names.get(base_key, feature)
        return feature

    @staticmethod
    def _aggregate_shap_by_feature(
        shap_dict: Dict[str, float],
    ) -> Dict[str, float]:
        """Aggregate SHAP values from OHE features to base features.

        Args:
            shap_dict: Dict of feature_name -> SHAP value.

        Returns:
            Dict of base_feature_name -> aggregated SHAP value.
        """
        aggregated: Dict[str, float] = {}
        for feature, value in shap_dict.items():
            base = ScoringService._get_base_feature_name(feature)
            aggregated[base] = aggregated.get(base, 0.0) + value
        return aggregated

    def get_feature_importance(
        self, client_data: Dict[str, Any]
    ) -> Optional[Dict[str, float]]:
        """Get feature importance using model's built-in feature importance.

        Args:
            client_data: Dictionary with client features.

        Returns:
            Dictionary with feature importance values or None.
        """
        try:
            if hasattr(self.model, "feature_importances_"):
                importance = self.model.feature_importances_
                if self.feature_names is not None:
                    return {
                        feature: float(imp)
                        for feature, imp in zip(self.feature_names, importance)
                    }
                else:
                    logger.warning("feature_names is None")
                    return None
            else:
                logger.warning("Model does not have feature_importances_ attribute")
                return None
        except Exception as e:
            logger.error(f"Failed to get feature importance: {e}")
            return None

    def explain_prediction(self, client_data: Dict[str, Any]) -> Dict[str, Any]:
        """Explain prediction with SHAP-based feature contributions.

        Args:
            client_data: Dictionary with client features.

        Returns:
            Dictionary with prediction and explanation.
        """
        result = self.predict(client_data)

        # --- Global feature importance (built-in) ---
        feature_importance = self.get_feature_importance(client_data)

        feature_contributions = []
        if self.feature_names is not None:
            for feature in self.feature_names:
                importance_value = (
                    feature_importance.get(feature, 0.0) if feature_importance else 0.0
                )
                feature_contributions.append(
                    {
                        "feature": feature,
                        "value": client_data.get(feature, 0),
                        "importance": importance_value,
                    }
                )

        feature_contributions.sort(key=lambda x: x["importance"], reverse=True)

        result["feature_contributions"] = feature_contributions[:10]
        result["model_version"] = Path(self.model_path).stem

        loan_percent = self.calculate_loan_percent_income(
            client_data.get("loan_amnt", 0), client_data.get("person_income", 1)
        )
        result["loan_percent_income"] = round(loan_percent, 2)

        # --- SHAP-based per-prediction explanation ---
        result["shap_contributions"] = self._compute_shap_contributions(client_data)

        return result

    def _compute_shap_contributions(
        self, client_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Compute SHAP-based per-prediction contributions using XGBoost native SHAP.

        Args:
            client_data: Dictionary with client features.

        Returns:
            Dict with 'base_value', 'probability_default', and 'contributions'
            (list of {display_name, value, shap_value, abs_shap}).
        """
        try:
            df = self._prepare_input_data(client_data)
            df_processed = self._preprocess_data(df)

            X = df_processed.values
            feature_list = self.feature_names or []
            if not feature_list:
                return {"base_value": 0.0, "probability_default": 0.0, "contributions": []}

            booster = self._get_booster()
            shap_values_arr = None
            expected_val = 0.0

            if booster is not None:
                # XGBoost native SHAP via pred_contribs
                dmat = xgb.DMatrix(X, feature_names=feature_list)
                contribs = booster.predict(dmat, pred_contribs=True)
                # contribs shape: (n_samples, n_features + 1)
                # Last column is the base value
                shap_values_arr = np.asarray(contribs[0, :-1]).flatten()
                expected_val = float(contribs[0, -1])
            elif hasattr(self.model, "predict") and hasattr(self.model, "predict_proba"):
                # Fallback: shap.PermutationExplainer with small background
                background = np.zeros((5, len(feature_list)), dtype=np.float32)
                def model_predict(x):
                    return self.model.predict_proba(x)[:, 1]
                explainer = shap.Explainer(model_predict, background, seed=42)
                sv = explainer(X)
                shap_values_arr = np.asarray(sv.values[0]).flatten()
                expected_val = float(sv.base_values[0])
            else:
                logger.warning("No method available for SHAP computation")
                return {"base_value": 0.0, "probability_default": 0.0, "contributions": []}

            # Build per-feature SHAP dict
            raw_shap = {}
            for i, feat in enumerate(feature_list):
                if i < len(shap_values_arr):
                    raw_shap[feat] = float(shap_values_arr[i])

            # Aggregate to base features (OHE-grouped)
            aggregated = self._aggregate_shap_by_feature(raw_shap)

            contributions = [
                {
                    "display_name": name,
                    "shap_value": round(val, 6),
                    "abs_shap": round(abs(val), 6),
                    "direction": "increases" if val > 0 else "decreases",
                }
                for name, val in aggregated.items()
            ]
            contributions.sort(key=lambda x: x["abs_shap"], reverse=True)

            return {
                "base_value": round(expected_val, 4),
                "probability_default": round(
                    float(
                        self.model.predict_proba(X)[0][1]
                        if hasattr(self.model, "predict_proba")
                        else 0.0
                    ),
                    4,
                ),
                "contributions": contributions,
            }
        except Exception as e:
            logger.error(f"Failed to compute SHAP contributions: {e}")
            return {"base_value": 0.0, "probability_default": 0.0, "contributions": []}

    def validate_input(self, client_data: Dict[str, Any]) -> Tuple[bool, str]:
        """Validate input data.

        Args:
            client_data: Dictionary with client features (raw categorical values).

        Returns:
            Tuple of (is_valid, error_message).
        """
        required_fields = [
            "person_age",
            "person_income",
            "person_home_ownership",
            "person_emp_length",
            "loan_intent",
            "loan_grade",
            "loan_amnt",
            "loan_int_rate",
            "cb_person_default_on_file",
            "cb_person_cred_hist_length",
            "region",
        ]

        missing_fields = [
            field for field in required_fields if field not in client_data
        ]
        if missing_fields:
            return False, f"Missing required fields: {', '.join(missing_fields)}"

        valid_regions = [
            "МОСКВА",
            "САНКТ-ПЕТЕРБУРГ",
            "МОСКОВСКАЯ_ОБЛАСТЬ",
            "НОВОСИБИРСК",
            "ЕКАТЕРИНБУРГ",
            "КАЗАНЬ",
            "НИЖНИЙ_НОВГОРОД",
            "ЧЕЛЯБИНСК",
            "ОМСК",
            "САМАРА",
            "КРАСНОДАР",
            "УРАЛ",
            "СИБИРЬ",
            "ДАЛЬНИЙ_ВОСТОК",
            "ДРУГИЕ_РЕГИОНЫ",
        ]

        if "region" in client_data:
            if client_data["region"] not in valid_regions:
                return (
                    False,
                    f"Invalid region '{client_data['region']}'. Must be one of: {', '.join(valid_regions)}",
                )

        numeric_fields = [
            "person_age",
            "person_income",
            "person_emp_length",
            "loan_amnt",
            "loan_int_rate",
            "cb_person_cred_hist_length",
        ]

        for field in numeric_fields:
            if field in client_data:
                try:
                    value = float(client_data[field])
                    if value < 0:
                        return False, f"Field '{field}' cannot be negative"
                except (ValueError, TypeError):
                    return False, f"Field '{field}' must be a number"

        if "person_age" in client_data:
            age = float(client_data["person_age"])
            if age < 18 or age > 100:
                return False, "Age must be between 18 and 100"

        return True, ""


# Global scoring service instance
_scoring_service: Optional["ScoringService"] = None
_scoring_service_lock = threading.Lock()


def get_scoring_service() -> "ScoringService":
    """Get or create global scoring service instance (thread-safe).

    Returns:
        ScoringService instance.
    """
    global _scoring_service
    if _scoring_service is None:
        with _scoring_service_lock:
            if _scoring_service is None:
                _scoring_service = ScoringService()
    return _scoring_service


def reset_scoring_service() -> None:
    """Reset global scoring service instance."""
    global _scoring_service
    _scoring_service = None
