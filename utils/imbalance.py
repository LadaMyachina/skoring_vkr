from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
from imblearn.combine import SMOTEENN
from typing import Tuple, Dict, Any, Union
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ImbalanceHandler:
    """Handler for imbalanced data using various resampling techniques.

    Supports SMOTE, ADASYN, RandomOverSampler, RandomUnderSampler, and SMOTEENN.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.samplers = {
            "smote": SMOTE(random_state=random_state),
            "adasyn": ADASYN(random_state=random_state),
            "random_oversample": RandomOverSampler(random_state=random_state),
            "random_undersample": RandomUnderSampler(random_state=random_state),
            "smoteenn": SMOTEENN(random_state=random_state),
        }
        self.feature_names = None

    def _validate_sampling_params(
        self, sampling_ratio: float, k_neighbors: int = None, n_neighbors: int = None
    ):
        """Validate sampling parameters.

        Args:
            sampling_ratio: Ratio of minority to majority after sampling
            k_neighbors: Number of nearest neighbors for SMOTE
            n_neighbors: Number of nearest neighbors for ADASYN

        Raises:
            ValueError: If parameters are invalid
        """
        if sampling_ratio <= 0:
            raise ValueError(f"sampling_ratio must be positive, got {sampling_ratio}")

        if k_neighbors is not None:
            if not isinstance(k_neighbors, int) or k_neighbors <= 0:
                raise ValueError(
                    f"k_neighbors must be a positive integer, got {k_neighbors}"
                )

        if n_neighbors is not None:
            if not isinstance(n_neighbors, int) or n_neighbors <= 0:
                raise ValueError(
                    f"n_neighbors must be a positive integer, got {n_neighbors}"
                )

    def apply_smote(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sampling_ratio: float = 1.0,
        k_neighbors: int = 5,
    ) -> Tuple[Union[np.ndarray, pd.DataFrame], Union[np.ndarray, pd.Series]]:
        """Apply SMOTE (Synthetic Minority Over-sampling Technique).

        Generates synthetic samples for minority class using k-nearest neighbors.

        Args:
            X: Feature matrix
            y: Target vector
            sampling_ratio: Ratio of minority to majority after sampling
            k_neighbors: Number of nearest neighbors for SMOTE

        Returns:
            Tuple of resampled (X, y)

        Raises:
            ValueError: If parameters are invalid
        """
        self._validate_sampling_params(sampling_ratio, k_neighbors=k_neighbors)

        logger.info(
            f"Applying SMOTE with sampling_ratio={sampling_ratio}, k_neighbors={k_neighbors}"
        )

        smote = SMOTE(
            sampling_strategy=sampling_ratio,
            k_neighbors=k_neighbors,
            random_state=self.random_state,
        )
        X_resampled, y_resampled = smote.fit_resample(X, y)

        if isinstance(X, pd.DataFrame):
            X_resampled = pd.DataFrame(X_resampled, columns=X.columns)

        logger.info(f"After SMOTE: {len(X_resampled)} samples (from {len(X)})")
        logger.info(
            f"Class distribution: {np.unique(y_resampled, return_counts=True)[1]}"
        )

        return X_resampled, y_resampled

    def apply_adasyn(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sampling_ratio: float = 1.0,
        n_neighbors: int = 5,
    ) -> Tuple[Union[np.ndarray, pd.DataFrame], Union[np.ndarray, pd.Series]]:
        """Apply ADASYN (Adaptive Synthetic Sampling).

        Generates synthetic samples focusing on difficult-to-learn minority samples.

        Args:
            X: Feature matrix
            y: Target vector
            sampling_ratio: Ratio of minority to majority after sampling
            n_neighbors: Number of nearest neighbors for ADASYN

        Returns:
            Tuple of resampled (X, y)

        Raises:
            ValueError: If parameters are invalid
        """
        self._validate_sampling_params(sampling_ratio, n_neighbors=n_neighbors)

        logger.info(
            f"Applying ADASYN with sampling_ratio={sampling_ratio}, n_neighbors={n_neighbors}"
        )

        adasyn = ADASYN(
            sampling_strategy=sampling_ratio,
            n_neighbors=n_neighbors,
            random_state=self.random_state,
        )
        X_resampled, y_resampled = adasyn.fit_resample(X, y)

        if isinstance(X, pd.DataFrame):
            X_resampled = pd.DataFrame(X_resampled, columns=X.columns)

        logger.info(f"After ADASYN: {len(X_resampled)} samples (from {len(X)})")
        logger.info(
            f"Class distribution: {np.unique(y_resampled, return_counts=True)[1]}"
        )

        return X_resampled, y_resampled

    def apply_random_oversample(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sampling_ratio: float = 1.0,
    ) -> Tuple[Union[np.ndarray, pd.DataFrame], Union[np.ndarray, pd.Series]]:
        """Apply Random Over-sampling.

        Randomly duplicates minority class samples.

        Args:
            X: Feature matrix
            y: Target vector
            sampling_ratio: Ratio of minority to majority after sampling

        Returns:
            Tuple of resampled (X, y)

        Raises:
            ValueError: If parameters are invalid
        """
        self._validate_sampling_params(sampling_ratio)

        logger.info(
            f"Applying Random Over-sampling with sampling_ratio={sampling_ratio}"
        )

        ros = RandomOverSampler(
            sampling_strategy=sampling_ratio, random_state=self.random_state
        )
        X_resampled, y_resampled = ros.fit_resample(X, y)

        if isinstance(X, pd.DataFrame):
            X_resampled = pd.DataFrame(X_resampled, columns=X.columns)

        logger.info(
            f"After Random Over-sampling: {len(X_resampled)} samples (from {len(X)})"
        )
        logger.info(
            f"Class distribution: {np.unique(y_resampled, return_counts=True)[1]}"
        )

        return X_resampled, y_resampled

    def apply_random_undersample(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sampling_ratio: float = 0.5,
    ) -> Tuple[Union[np.ndarray, pd.DataFrame], Union[np.ndarray, pd.Series]]:
        """Apply Random Under-sampling.

        Randomly removes majority class samples.

        Args:
            X: Feature matrix
            y: Target vector
            sampling_ratio: Ratio of minority to majority after sampling

        Returns:
            Tuple of resampled (X, y)

        Raises:
            ValueError: If parameters are invalid
        """
        self._validate_sampling_params(sampling_ratio)

        logger.info(
            f"Applying Random Under-sampling with sampling_ratio={sampling_ratio}"
        )

        rus = RandomUnderSampler(
            sampling_strategy=sampling_ratio, random_state=self.random_state
        )
        X_resampled, y_resampled = rus.fit_resample(X, y)

        if isinstance(X, pd.DataFrame):
            X_resampled = pd.DataFrame(X_resampled, columns=X.columns)

        logger.info(
            f"After Random Under-sampling: {len(X_resampled)} samples (from {len(X)})"
        )
        logger.info(
            f"Class distribution: {np.unique(y_resampled, return_counts=True)[1]}"
        )

        return X_resampled, y_resampled

    def apply_smoteenn(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sampling_ratio: float = 0.5,
        k_neighbors: int = 5,
    ) -> Tuple[Union[np.ndarray, pd.DataFrame], Union[np.ndarray, pd.Series]]:
        """Apply SMOTEENN (SMOTE + Edited Nearest Neighbors).

        Combines over-sampling with SMOTE and cleaning with ENN.

        Args:
            X: Feature matrix
            y: Target vector
            sampling_ratio: Ratio for SMOTE step
            k_neighbors: Number of nearest neighbors for SMOTE

        Returns:
            Tuple of resampled (X, y)

        Raises:
            ValueError: If parameters are invalid
        """
        self._validate_sampling_params(sampling_ratio, k_neighbors=k_neighbors)

        logger.info(
            f"Applying SMOTEENN with sampling_ratio={sampling_ratio}, k_neighbors={k_neighbors}"
        )

        smoteenn = SMOTEENN(
            sampling_strategy=sampling_ratio,
            smote=SMOTE(k_neighbors=k_neighbors, random_state=self.random_state),
            random_state=self.random_state,
        )
        X_resampled, y_resampled = smoteenn.fit_resample(X, y)

        if isinstance(X, pd.DataFrame):
            X_resampled = pd.DataFrame(X_resampled, columns=X.columns)

        logger.info(f"After SMOTEENN: {len(X_resampled)} samples (from {len(X)})")
        logger.info(
            f"Class distribution: {np.unique(y_resampled, return_counts=True)[1]}"
        )

        return X_resampled, y_resampled

    def apply_tomek(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[Union[np.ndarray, pd.DataFrame], Union[np.ndarray, pd.Series]]:
        """Apply Tomek Links for data cleaning.

        Removes pairs of nearest neighbors belonging to different classes.
        These objects are typically boundary or noisy and can be removed.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Tuple of resampled (X, y)
        """
        logger.info("Applying Tomek Links for data cleaning")

        tomek = TomekLinks()
        X_resampled, y_resampled = tomek.fit_resample(X, y)

        if isinstance(X, pd.DataFrame):
            X_resampled = pd.DataFrame(X_resampled, columns=X.columns)

        logger.info(f"After Tomek Links: {len(X_resampled)} samples (from {len(X)})")
        logger.info(
            f"Class distribution: {np.unique(y_resampled, return_counts=True)[1]}"
        )

        return X_resampled, y_resampled

    def compare_methods(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        methods: list = None,
    ) -> Dict[
        str, Tuple[Union[np.ndarray, pd.DataFrame], Union[np.ndarray, pd.Series]]
    ]:
        """Compare multiple resampling methods.

        Args:
            X: Feature matrix
            y: Target vector
            methods: List of methods to apply ('smote', 'adasyn', etc.)
                     If None, applies all methods

        Returns:
            Dictionary mapping method names to resampled (X, y) tuples
        """
        if methods is None:
            methods = [
                "smote",
                "adasyn",
                "random_oversample",
                "random_undersample",
                "smoteenn",
                "tomek",
            ]

        # Method mapping to avoid if/elif chains
        method_map = {
            "smote": self.apply_smote,
            "adasyn": self.apply_adasyn,
            "random_oversample": self.apply_random_oversample,
            "random_undersample": self.apply_random_undersample,
            "smoteenn": self.apply_smoteenn,
            "tomek": self.apply_tomek,
        }

        results = {}

        for method in methods:
            if method not in method_map:
                logger.warning(f"Unknown method: {method}")
                continue

            try:
                results[method] = method_map[method](X, y)
            except Exception as e:
                logger.error(f"Error applying {method}: {e}")

        return results

    def save_synthetic_data(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        method_name: str,
        filepath: str = None,
    ):
        """Save resampled data to file.

        Args:
            X: Resampled feature matrix
            y: Resampled target vector
            method_name: Name of resampling method used
            filepath: Path to save data. If None, uses default path
        """
        if filepath is None:
            filepath = (
                Path(__file__).parent.parent
                / "data"
                / "synthetic"
                / f"{method_name}_resampled.csv"
            )
        else:
            filepath = Path(filepath)

        if isinstance(X, np.ndarray):
            if self.feature_names is not None:
                df = pd.DataFrame(X, columns=self.feature_names)
            else:
                df = pd.DataFrame(
                    X, columns=[f"feature_{i}" for i in range(X.shape[1])]
                )
        else:
            df = X.copy()

        df["target"] = y
        df["method"] = method_name

        filepath.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(filepath, index=False)
        logger.info(f"Saved synthetic data to {filepath}")

    def get_class_distribution(self, y: Union[np.ndarray, pd.Series]) -> Dict[int, int]:
        """Get class distribution.

        Args:
            y: Target vector

        Returns:
            Dictionary mapping class values to counts
        """
        unique, counts = np.unique(y, return_counts=True)
        return dict(zip(unique, counts))


def main():
    """Main function to test imbalance handling."""
    try:
        from preprocessing import DataPreprocessor
    except ImportError:
        from utils.preprocessing import DataPreprocessor

    handler = ImbalanceHandler(random_state=42)

    data_path = Path(__file__).parent.parent / "data" / "raw" / "credit_data.csv"

    if not data_path.exists():
        logger.error(f"Data file not found at {data_path}")
        return

    preprocessor = DataPreprocessor()
    df = preprocessor.load_data(str(data_path))
    df = preprocessor.preprocess(df, fit=True)
    X, y = preprocessor.get_features_target(df)

    logger.info("Original class distribution:")
    logger.info(handler.get_class_distribution(y))

    handler.feature_names = X.columns.tolist() if isinstance(X, pd.DataFrame) else None

    results = handler.compare_methods(X, y)

    for method_name, (X_res, y_res) in results.items():
        handler.save_synthetic_data(X_res, y_res, method_name)
        logger.info(f"{method_name}: {handler.get_class_distribution(y_res)}")


if __name__ == "__main__":
    main()
