"""API routes for credit risk scoring system."""

import logging
from datetime import datetime
from typing import Any, Dict

from flask import (
    Blueprint,
    Response,
    jsonify,
    render_template,
    request,
)

from backend.services import get_data_service, get_scoring_service
from backend.api.schemas import CreditApplicationRequest

logger = logging.getLogger(__name__)

api_bp = Blueprint("api", __name__)


def _create_success_response(data: Dict[str, Any]) -> Dict[str, Any]:
    """Create a standardized success response.

    Args:
        data: Response data.

    Returns:
        Standardized success response dictionary.
    """
    return {"success": True, "data": data}


def _create_error_response(error: str, status_code: int = 400) -> tuple:
    """Create a standardized error response.

    Args:
        error: Error message.
        status_code: HTTP status code.

    Returns:
        Tuple of (response_dict, status_code).
    """
    return jsonify({"success": False, "error": error}), status_code


@api_bp.route("/", methods=["GET"])
def index():
    """Render main page with UI."""
    try:
        data_service = get_data_service()
        stats = data_service.get_statistics()

        return render_template("index.html", stats=stats)
    except Exception as e:
        logger.error(f"Error rendering main page: {e}")
        return render_template("index.html", stats=None)


@api_bp.route("/health", methods=["GET"])
def health():
    """Health check endpoint.

    ---
    tags:
      - System
    summary: Health check
    description: Checks if all services (scoring service, data service) are operational.
    responses:
      200:
        description: All services are healthy
        content:
          application/json:
            schema:
              type: object
              properties:
                success:
                  type: boolean
                  example: true
                data:
                  type: object
                  properties:
                    status:
                      type: string
                      example: "healthy"
      503:
        description: Service unavailable - one or more services failed
        content:
          application/json:
            schema:
              type: object
              properties:
                success:
                  type: boolean
                  example: false
                error:
                  type: string
                  example: "Service unhealthy"
    """
    try:
        # Try to load services to verify they're working
        _ = get_scoring_service()
        _ = get_data_service()
        return jsonify(_create_success_response({"status": "healthy"}))
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return _create_error_response("Service unhealthy", 503)


@api_bp.route("/scoring/new", methods=["GET"])
def new_application():
    """Render new application form."""
    try:
        scoring_service = get_scoring_service()
        feature_names = scoring_service.feature_names

        categorical_options = {
            "person_home_ownership": ["Аренда", "Ипотека", "Собственное", "Другое"],
            "loan_intent": [
                "Личные нужды",
                "Образование",
                "Медицина",
                "Бизнес",
                "Ремонт жилья",
                "Рефинансирование",
            ],
            "loan_grade": ["A", "B", "C", "D", "E", "F", "G"],
            "cb_person_default_on_file": ["Да", "Нет"],
            "region": [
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
            ],
        }

        return render_template(
            "new_application.html",
            feature_names=feature_names,
            categorical_options=categorical_options,
        )
    except Exception as e:
        logger.error(f"Error rendering new application form: {e}")
        return _create_error_response("Failed to load application form", 500)


@api_bp.route("/api/score", methods=["POST"])
def score_application():
    """Score application endpoint.

    ---
    tags:
      - Scoring
    summary: Score a credit application (Russian version)
    description: |
      Submits a credit application for risk assessment. The system evaluates the application
      using a trained XGBoost model and returns risk metrics, credit decision, and
      feature importance explanations.
      All amounts are in RUB (Russian Rubles).
    requestBody:
      required: true
      content:
        application/json:
          schema:
            type: object
            required:
              - person_age
              - person_income
              - person_home_ownership
              - person_emp_length
              - loan_intent
              - loan_grade
              - loan_amnt
              - loan_int_rate
              - cb_person_default_on_file
              - cb_person_cred_hist_length
              - region
            properties:
              person_age:
                type: integer
                description: Age of the person in years
                minimum: 18
                maximum: 100
                example: 35
              person_income:
                type: number
                description: Annual income in RUB
                minimum: 0
                example: 1200000
              person_home_ownership:
                type: string
                description: Home ownership status
                enum: [RENT, MORTGAGE, OWN, OTHER]
                example: "RENT"
              person_emp_length:
                type: number
                description: Employment length in years
                minimum: 0
                example: 5.5
              loan_intent:
                type: string
                description: Purpose of the loan
                enum: [PERSONAL, EDUCATION, MEDICAL, VENTURE, HOMEIMPROVEMENT, DEBTCONSOLIDATION]
                example: "PERSONAL"
              loan_grade:
                type: string
                description: Loan grade assigned by the bank
                enum: [A, B, C, D, E, F, G]
                example: "B"
              loan_amnt:
                type: number
                description: Loan amount requested (in RUB)
                minimum: 0
                example: 350000
              loan_int_rate:
                type: number
                description: Interest rate on the loan (percentage)
                minimum: 0
                maximum: 100
                example: 12.5
              cb_person_default_on_file:
                type: string
                description: Historical default flag
                enum: [Y, N]
                example: "N"
              cb_person_cred_hist_length:
                type: integer
                description: Credit history length in years
                minimum: 0
                example: 10
              region:
                type: string
                description: Russian region where the applicant resides
                enum: [MOSCOW, ST_PETERSBURG, MOSCOW_OBLAST, NOVOSIBIRSK, EKATERINBURG, KAZAN, NIZHNY_NOVGOROD, CHELYABINSK, OMSK, SAMARA, KRASNODAR, URAL_REGION, SIBERIA, FAR_EAST, OTHER_REGIONS]
                example: "MOSCOW"
    responses:
      200:
        description: Application scored successfully
        content:
          application/json:
            schema:
              type: object
              properties:
                success:
                  type: boolean
                  example: true
                data:
                  type: object
                  properties:
                    application_id:
                      type: integer
                      description: Unique identifier for the application
                      example: 42
                    probability_default:
                      type: number
                      description: Probability of loan default (0-1)
                      minimum: 0
                      maximum: 1
                      example: 0.23
                    risk_level:
                      type: string
                      description: Risk classification
                      enum: [low, medium, high]
                      example: "low"
                    credit_decision:
                      type: string
                      description: Credit approval decision
                      enum: [APPROVED, REJECTED, MANUAL_REVIEW]
                      example: "APPROVED"
                    model_version:
                      type: string
                      example: "xgboost_v1.0"
                    feature_contributions:
                      type: array
                      description: Top features influencing the prediction
                      items:
                        type: object
                        properties:
                          feature:
                            type: string
                            example: "loan_int_rate"
                          importance:
                            type: number
                            example: 0.35
      400:
        description: Invalid input data
        content:
          application/json:
            schema:
              type: object
              properties:
                success:
                  type: boolean
                  example: false
                error:
                  type: string
                  example: "Missing required field: person_age"
      500:
        description: Internal server error during scoring
    """
    try:
        data = request.get_json()

        if not data:
            return _create_error_response("No data provided", 400)

        try:
            validated_data = CreditApplicationRequest.model_validate(data)
            client_data = validated_data.to_dict()
        except Exception as e:
            return _create_error_response(f"Validation error: {str(e)}", 400)

        logger.info(f"Received scoring request with data: {list(client_data.keys())}")

        scoring_service = get_scoring_service()
        result = scoring_service.explain_prediction(client_data)

        # Save to database
        data_service = get_data_service()
        application_id = data_service.save_application(
            client_data=client_data,
            prediction_result=result["probability_default"],
            risk_level=result["risk_level"],
            credit_decision=result["credit_decision"],
            model_version=result.get("model_version", "unknown"),
            feature_importance={
                fc["feature"]: fc["importance"]
                for fc in result.get("feature_contributions", [])
            },
            shap_contributions=result.get("shap_contributions"),
        )

        # Add application ID to result
        result["application_id"] = application_id

        logger.info(
            f"Application scored successfully: ID={application_id}, "
            f"Risk={result['risk_level']}, Decision={result['credit_decision']}"
        )

        return jsonify(_create_success_response(result))

    except Exception as e:
        logger.error(f"Error scoring application: {e}")
        return _create_error_response(f"Failed to score application: {str(e)}", 500)


@api_bp.route("/scoring/result/<int:application_id>", methods=["GET"])
def get_result(application_id: int):
    """Get application result by ID."""
    try:
        data_service = get_data_service()
        application = data_service.get_application(application_id)

        if not application:
            return _create_error_response(
                f"Application with ID {application_id} not found", 404
            )

        # Render result page
        return render_template("result.html", application=application)

    except Exception as e:
        logger.error(f"Error getting application result: {e}")
        return _create_error_response("Failed to retrieve result", 500)


@api_bp.route("/history", methods=["GET"])
def get_history():
    """Get application history.

    ---
    tags:
      - Applications
    summary: Get application history
    description: |
      Retrieves a paginated list of credit applications with optional filtering
      by risk level, decision, and date range. Returns JSON if Accept header
      is 'application/json', otherwise renders HTML page.
    parameters:
      - name: limit
        in: query
        description: Maximum number of results to return
        schema:
          type: integer
          minimum: 1
          maximum: 100
          default: 50
        example: 20
      - name: offset
        in: query
        description: Number of results to skip for pagination
        schema:
          type: integer
          minimum: 0
          default: 0
        example: 0
      - name: risk_level
        in: query
        description: Filter by risk level
        schema:
          type: string
          enum: [low, medium, high]
        example: "high"
      - name: decision
        in: query
        description: Filter by credit decision
        schema:
          type: string
          enum: [APPROVED, REJECTED, MANUAL_REVIEW]
        example: "APPROVED"
      - name: date_from
        in: query
        description: Filter applications from this date (ISO format)
        schema:
          type: string
          format: date-time
        example: "2024-01-01T00:00:00"
      - name: date_to
        in: query
        description: Filter applications up to this date (ISO format)
        schema:
          type: string
          format: date-time
        example: "2024-12-31T23:59:59"
    responses:
      200:
        description: List of applications retrieved successfully
        content:
          application/json:
            schema:
              type: object
              properties:
                success:
                  type: boolean
                  example: true
                data:
                  type: object
                  properties:
                    applications:
                      type: array
                      items:
                        type: object
                        properties:
                          id:
                            type: integer
                          client_data:
                            type: object
                          prediction_result:
                            type: number
                          risk_level:
                            type: string
                          credit_decision:
                            type: string
                          timestamp:
                            type: string
                            format: date-time
                    total:
                      type: integer
                      description: Total number of matching applications
                      example: 150
                    limit:
                      type: integer
                      example: 50
                    offset:
                      type: integer
                      example: 0
      400:
        description: Invalid query parameters (e.g., invalid date format)
    """
    try:
        # Get query parameters
        limit = request.args.get("limit", type=int, default=50)
        offset = request.args.get("offset", type=int, default=0)
        risk_level = request.args.get("risk_level", type=str, default=None)
        decision = request.args.get("decision", type=str, default=None)

        # Parse date parameters
        date_from = None
        date_to = None

        date_from_str = request.args.get("date_from")
        if date_from_str:
            try:
                date_from = datetime.fromisoformat(date_from_str)
            except ValueError:
                return _create_error_response("Invalid date_from format", 400)

        date_to_str = request.args.get("date_to")
        if date_to_str:
            try:
                date_to = datetime.fromisoformat(date_to_str)
            except ValueError:
                return _create_error_response("Invalid date_to format", 400)

        data_service = get_data_service()

        # Get applications and total count
        applications = data_service.get_all_applications(
            limit=limit,
            offset=offset,
            risk_level=risk_level,
            decision=decision,
            date_from=date_from,
            date_to=date_to,
        )

        total_count = data_service.get_applications_count(
            risk_level=risk_level,
            decision=decision,
        )

        # Check if request wants JSON or HTML
        if request.headers.get("Accept") == "application/json":
            return jsonify(
                _create_success_response(
                    {
                        "applications": applications,
                        "total": total_count,
                        "limit": limit,
                        "offset": offset,
                    }
                )
            )
        else:
            # Get statistics for the UI
            stats = data_service.get_statistics()
            return render_template(
                "history.html",
                applications=applications,
                total=total_count,
                limit=limit,
                offset=offset,
                approved=stats.get("approved", 0),
                rejected=stats.get("rejected", 0),
            )

    except Exception as e:
        logger.error(f"Error getting history: {e}")
        return _create_error_response("Failed to retrieve history", 500)


@api_bp.route("/api/export", methods=["GET"])
def export_data():
    """Export data endpoint.

    ---
    tags:
      - Applications
    summary: Export applications to CSV
    description: |
      Exports credit applications data to CSV format with optional filtering.
      The response is a downloadable CSV file.
    produces:
      - text/csv
    parameters:
      - name: risk_level
        in: query
        description: Filter by risk level
        schema:
          type: string
          enum: [low, medium, high]
        example: "high"
      - name: decision
        in: query
        description: Filter by credit decision
        schema:
          type: string
          enum: [APPROVED, REJECTED, MANUAL_REVIEW]
        example: "APPROVED"
      - name: date_from
        in: query
        description: Filter applications from this date (ISO format)
        schema:
          type: string
          format: date-time
        example: "2024-01-01T00:00:00"
      - name: date_to
        in: query
        description: Filter applications up to this date (ISO format)
        schema:
          type: string
          format: date-time
        example: "2024-12-31T23:59:59"
    responses:
      200:
        description: CSV file with applications data
        content:
          text/csv:
            schema:
              type: string
              format: binary
            example: |
              id,prediction_result,risk_level,credit_decision,timestamp,model_version
              1,0.23,low,APPROVED,2024-01-15T10:30:00,xgboost_v1.0
              2,0.85,high,REJECTED,2024-01-16T14:20:00,xgboost_v1.0
        headers:
          Content-Disposition:
            description: Filename for the downloaded CSV
            schema:
              type: string
              example: 'attachment; filename=credit_applications_20240115_103000.csv'
      404:
        description: No data found matching the criteria
        content:
          application/json:
            schema:
              type: object
              properties:
                success:
                  type: boolean
                  example: false
                error:
                  type: string
                  example: "No data to export"
    """
    try:
        # Get query parameters
        risk_level = request.args.get("risk_level", type=str, default=None)
        decision = request.args.get("decision", type=str, default=None)

        # Parse date parameters
        date_from = None
        date_to = None

        date_from_str = request.args.get("date_from")
        if date_from_str:
            try:
                date_from = datetime.fromisoformat(date_from_str)
            except ValueError:
                return _create_error_response("Invalid date_from format", 400)

        date_to_str = request.args.get("date_to")
        if date_to_str:
            try:
                date_to = datetime.fromisoformat(date_to_str)
            except ValueError:
                return _create_error_response("Invalid date_to format", 400)

        data_service = get_data_service()
        csv_content = data_service.export_to_csv(
            risk_level=risk_level,
            decision=decision,
            date_from=date_from,
            date_to=date_to,
        )

        if not csv_content:
            return _create_error_response("No data to export", 404)

        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"credit_applications_{timestamp}.csv"

        return Response(
            csv_content,
            mimetype="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename={filename}",
                "Content-Type": "text/csv; charset=utf-8",
            },
        )

    except Exception as e:
        logger.error(f"Error exporting data: {e}")
        return _create_error_response("Failed to export data", 500)


@api_bp.route("/api/application/<int:application_id>", methods=["GET"])
def get_application_api(application_id: int):
    """Get application by ID (API endpoint).

    ---
    tags:
      - Applications
    summary: Get application details
    description: Retrieves detailed information about a specific credit application by its ID.
    parameters:
      - name: application_id
        in: path
        required: true
        description: Unique identifier of the application
        schema:
          type: integer
          minimum: 1
          example: 42
    responses:
      200:
        description: Application found and returned successfully
        content:
          application/json:
            schema:
              type: object
              properties:
                success:
                  type: boolean
                  example: true
                data:
                  type: object
                  properties:
                    id:
                      type: integer
                      example: 42
                    client_data:
                      type: object
                      description: Client information submitted with the application
                    prediction_result:
                      type: number
                      description: Probability of default
                      example: 0.23
                    risk_level:
                      type: string
                      enum: [low, medium, high]
                      example: "low"
                    credit_decision:
                      type: string
                      enum: [APPROVED, REJECTED, MANUAL_REVIEW]
                      example: "APPROVED"
                    timestamp:
                      type: string
                      format: date-time
                      example: "2024-01-15T10:30:00"
                    model_version:
                      type: string
                      example: "xgboost_v1.0"
                    feature_importance:
                      type: object
                      description: Feature importance scores
      404:
        description: Application not found
        content:
          application/json:
            schema:
              type: object
              properties:
                success:
                  type: boolean
                  example: false
                error:
                  type: string
                  example: "Application with ID 42 not found"
    """
    try:
        data_service = get_data_service()
        application = data_service.get_application(application_id)

        if not application:
            return _create_error_response(
                f"Application with ID {application_id} not found", 404
            )

        return jsonify(_create_success_response(application))

    except Exception as e:
        logger.error(f"Error getting application: {e}")
        return _create_error_response("Failed to retrieve application", 500)


@api_bp.errorhandler(429)
def ratelimit_handler(e):
    """Handle rate limit exceeded errors."""
    return (
        jsonify(
            {
                "success": False,
                "error": "Rate limit exceeded. Please try again later.",
                "retry_after": getattr(e, "retry_after", 60),
            }
        ),
        429,
    )
