"""Database models for credit risk scoring system."""

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import JSON, DateTime, Float, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, validates


class Base(DeclarativeBase):
    """Base class for all models."""

    pass


# Constants for credit decision values
CREDIT_DECISION_APPROVED = "approved"
CREDIT_DECISION_REJECTED = "rejected"
VALID_CREDIT_DECISIONS = {CREDIT_DECISION_APPROVED, CREDIT_DECISION_REJECTED}


class CreditApplication(Base):
    """Model for storing credit scoring applications.

    Attributes:
        id: Primary key, auto-incremented
        client_data: JSON with client features
        prediction_result: Probability of default (0.0 - 1.0)
        risk_level: Risk level (high/medium/low)
        credit_decision: Credit decision (approved/rejected)
        timestamp: Application date and time
        model_version: Version of the model used
        feature_importance: JSON with feature importance values
    """

    __tablename__ = "credit_applications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_data: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    prediction_result: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    credit_decision: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False, index=True
    )
    model_version: Mapped[str] = mapped_column(String(50), nullable=False)
    feature_importance: Mapped[Optional[Dict[str, float]]] = mapped_column(
        JSON, nullable=True
    )
    shap_contributions: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON, nullable=True
    )

    @validates("credit_decision")
    def validate_credit_decision(self, key: str, value: str) -> str:
        """Validate and normalize credit_decision to lowercase."""
        if value.upper() not in {"APPROVED", "REJECTED"}:
            raise ValueError(
                f"Invalid credit_decision '{value}'. Must be 'approved' or 'rejected'"
            )
        return value.lower()

    @validates("risk_level")
    def validate_risk_level(self, key: str, value: str) -> str:
        """Validate risk_level."""
        valid_levels = {"high", "medium", "low"}
        if value.lower() not in valid_levels:
            raise ValueError(
                f"Invalid risk_level '{value}'. Must be 'high', 'medium', or 'low'"
            )
        return value.lower()

    def __repr__(self) -> str:
        """String representation of the model."""
        return (
            f"<CreditApplication(id={self.id}, "
            f"risk_level='{self.risk_level}', "
            f"decision='{self.credit_decision}', "
            f"timestamp='{self.timestamp}')>"
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert model to dictionary.

        Returns:
            Dictionary representation of the application
        """
        return {
            "id": self.id,
            "client_data": self.client_data,
            "prediction_result": round(self.prediction_result, 4),
            "risk_level": self.risk_level,
            "credit_decision": self.credit_decision,
            "timestamp": (self.timestamp.isoformat() if self.timestamp else None),
            "model_version": self.model_version,
            "feature_importance": self.feature_importance,
            "shap_contributions": self.shap_contributions,
        }
