"""Data service for database operations."""

import csv
import io
import logging
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import func

from backend.database.db import db_session_scope
from backend.database.models import CreditApplication

logger = logging.getLogger(__name__)


class DataService:
    """Service for database operations."""

    def save_application(
        self,
        client_data: Dict[str, Any],
        prediction_result: float,
        risk_level: str,
        credit_decision: str,
        model_version: str,
        feature_importance: Optional[Dict[str, float]] = None,
        shap_contributions: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Save a new credit application to the database.

        Args:
            client_data: Dictionary with client features.
            prediction_result: Probability of default.
            risk_level: Risk level (high/medium/low).
            credit_decision: Credit decision (approved/rejected).
            model_version: Version of the model used.
            feature_importance: Dictionary with feature importance values.

        Returns:
            ID of the created application.
        """
        application = CreditApplication(
            client_data=client_data,
            prediction_result=prediction_result,
            risk_level=risk_level,
            credit_decision=credit_decision,
            model_version=model_version,
            feature_importance=feature_importance,
            shap_contributions=shap_contributions,
        )

        with db_session_scope() as session:
            session.add(application)
            session.flush()  # Flush to get the ID
            application_id = application.id
            logger.info(f"Saved application with ID: {application_id}")

        return application_id

    def get_application(self, application_id: int) -> Optional[Dict[str, Any]]:
        """Get application by ID.

        Args:
            application_id: Application ID.

        Returns:
            Application data as dictionary or None if not found.
        """
        with db_session_scope() as session:
            application = (
                session.query(CreditApplication)
                .filter(CreditApplication.id == application_id)
                .first()
            )

            if application:
                return application.to_dict()
            return None

    def get_all_applications(
        self,
        limit: Optional[int] = None,
        offset: int = 0,
        risk_level: Optional[str] = None,
        decision: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """Get all applications with optional filtering.

        Args:
            limit: Maximum number of applications to return.
            offset: Number of applications to skip.
            risk_level: Filter by risk level.
            decision: Filter by credit decision.
            date_from: Filter by date from.
            date_to: Filter by date to.

        Returns:
            List of application dictionaries.
        """
        with db_session_scope() as session:
            query = session.query(CreditApplication)

            # Apply filters
            if risk_level:
                query = query.filter(CreditApplication.risk_level == risk_level.lower())

            if decision:
                query = query.filter(
                    CreditApplication.credit_decision == decision.lower()
                )

            if date_from:
                query = query.filter(CreditApplication.timestamp >= date_from)

            if date_to:
                query = query.filter(CreditApplication.timestamp <= date_to)

            # Order by timestamp descending (newest first)
            query = query.order_by(CreditApplication.timestamp.desc())

            # Apply pagination
            if offset:
                query = query.offset(offset)

            if limit:
                query = query.limit(limit)

            applications = query.all()
            return [app.to_dict() for app in applications]

    def get_applications_count(
        self,
        risk_level: Optional[str] = None,
        decision: Optional[str] = None,
    ) -> int:
        """Get total count of applications with optional filtering.

        Args:
            risk_level: Filter by risk level.
            decision: Filter by credit decision.

        Returns:
            Total count of applications.
        """
        with db_session_scope() as session:
            query = session.query(CreditApplication)

            if risk_level:
                query = query.filter(CreditApplication.risk_level == risk_level.lower())

            if decision:
                query = query.filter(
                    CreditApplication.credit_decision == decision.lower()
                )

            return query.count()

    def export_to_csv(
        self,
        risk_level: Optional[str] = None,
        decision: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None,
    ) -> str:
        """Export applications to CSV format.

        Args:
            risk_level: Filter by risk level.
            decision: Filter by credit decision.
            date_from: Filter by date from.
            date_to: Filter by date to.

        Returns:
            CSV content as string.
        """
        applications = self.get_all_applications(
            risk_level=risk_level,
            decision=decision,
            date_from=date_from,
            date_to=date_to,
        )

        if not applications:
            return ""

        # Create CSV content
        output = io.StringIO()
        writer = csv.writer(output)

        # Write header
        headers = [
            "id",
            "timestamp",
            "prediction_result",
            "risk_level",
            "credit_decision",
            "model_version",
        ]

        # Add client data fields
        client_fields: List[str] = []
        if applications:
            first_app = applications[0]
            client_fields = list(first_app["client_data"].keys())
            headers.extend(client_fields)

        writer.writerow(headers)

        # Write data
        for app in applications:
            row = [
                app["id"],
                app["timestamp"],
                app["prediction_result"],
                app["risk_level"],
                app["credit_decision"],
                app["model_version"],
            ]

            # Add client data values
            for field in client_fields:
                row.append(app["client_data"].get(field, ""))

            writer.writerow(row)

        return output.getvalue()

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about applications.

        Returns:
            Dictionary with statistics.
        """
        with db_session_scope() as session:
            total = session.query(CreditApplication).count()

            decision_counts = dict(
                session.query(CreditApplication.credit_decision, func.count(CreditApplication.id))
                .group_by(CreditApplication.credit_decision)
                .all()
            )

            risk_counts = dict(
                session.query(CreditApplication.risk_level, func.count(CreditApplication.id))
                .group_by(CreditApplication.risk_level)
                .all()
            )

            approved = decision_counts.get("approved", 0)
            rejected = decision_counts.get("rejected", 0)

            return {
                "total_applications": total,
                "approved": approved,
                "rejected": rejected,
                "approval_rate": round(approved / total, 4) if total > 0 else 0.0,
                "high_risk": risk_counts.get("high", 0),
                "medium_risk": risk_counts.get("medium", 0),
                "low_risk": risk_counts.get("low", 0),
            }


# Global data service instance
_data_service: Optional["DataService"] = None
_data_service_lock = threading.Lock()


def get_data_service() -> "DataService":
    """Get or create global data service instance (thread-safe).

    Returns:
        DataService instance.
    """
    global _data_service
    if _data_service is None:
        with _data_service_lock:
            if _data_service is None:
                _data_service = DataService()
    return _data_service


def reset_data_service() -> None:
    """Reset global data service instance."""
    global _data_service
    _data_service = None
