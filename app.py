import logging
from pathlib import Path

import yaml
from flasgger import Swagger
from flask import Flask
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

# Swagger configuration
SWAGGER_CONFIG = {
    "headers": [],
    "specs": [
        {
            "endpoint": "apispec_1",
            "route": "/apispec_1.json",
            "rule_filter": lambda rule: True,
            "model_filter": lambda tag: True,
        }
    ],
    "static_url_path": "/flasgger_static",
    "swagger_ui": True,
    "specs_route": "/apidocs",
    "title": "Кредитный скоринг онлайн API",
    "description": (
        "API для интеллектуальной оценки кредитного риска с использованием машинного обучения"
    ),
    "version": "1.0.0",
    "termsOfService": "",
    "contact": {
        "name": "Кредитный скоринг онлайн",
    },
    "license": {
        "name": "MIT",
    },
}


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file.

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_app(config_path: str = "config/config.yaml") -> Flask:
    """Create and configure Flask application.

    Args:
        config_path: Path to config file

    Returns:
        Configured Flask application
    """
    # Configure template and static folders
    template_dir = Path(__file__).parent / "frontend" / "templates"
    static_dir = Path(__file__).parent / "frontend" / "static"

    app = Flask(
        __name__, template_folder=str(template_dir), static_folder=str(static_dir)
    )

    # Initialize rate limiter
    limiter = Limiter(
        key_func=get_remote_address,
        app=app,
        default_limits=["100 per hour"],
        storage_uri="memory://",
    )

    # Enable CORS for Swagger UI
    CORS(app)

    config = load_config(config_path)
    app.config.update(config)

    setup_logging(app)

    init_database(app)

    register_blueprints(app)

    # Initialize Swagger for API documentation
    Swagger(app, config=SWAGGER_CONFIG)

    @app.template_filter("risk_text")
    def risk_text(level):
        translations = {"high": "Высокий", "medium": "Средний", "low": "Низкий"}
        return translations.get(level, level)

    return app


def init_database(app: Flask) -> None:
    """Initialize database connection.

    Args:
        app: Flask application instance
    """
    try:
        from backend.database import init_db

        db_path = app.config.get("database", {}).get(
            "path", "backend/database/credit_risk.db"
        )
        init_db(db_path)
        app.logger.info(f"Database initialized at {db_path}")
    except Exception as e:
        app.logger.warning(f"Database initialization failed: {e}")


def setup_logging(app: Flask) -> None:
    """Configure logging for the application.

    Args:
        app: Flask application instance
    """
    is_debug = app.config.get("app", {}).get("debug")
    log_level = logging.DEBUG if is_debug else logging.INFO
    fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(level=log_level, format=fmt)


def register_blueprints(app: Flask) -> None:
    """Register Flask blueprints for API routes.

    Args:
        app: Flask application instance
    """
    try:
        from backend.api.routes import api_bp

        app.register_blueprint(api_bp)
    except ImportError:
        app.logger.warning("API blueprint not found, skipping registration")


if __name__ == "__main__":
    app = create_app()
    host = app.config.get("app", {}).get("host", "0.0.0.0")
    port = app.config.get("app", {}).get("port", 5000)
    debug = app.config.get("app", {}).get("debug", True)

    app.logger.info(
        f"Starting {app.config.get('app', {}).get('name')} on {host}:{port}"
    )
    app.run(host=host, port=port, debug=debug)
