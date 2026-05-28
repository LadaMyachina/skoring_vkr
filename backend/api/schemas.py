"""Pydantic schemas for request/response validation."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class HomeOwnership(str, Enum):
    СОБСТВЕННОЕ = "Собственное"
    АРЕНДА = "Аренда"
    ИПОТЕКА = "Ипотека"
    ДРУГОЕ = "Другое"


class LoanIntent(str, Enum):
    ЛИЧНЫЕ_НУЖДЫ = "Личные нужды"
    ОБРАЗОВАНИЕ = "Образование"
    МЕДИЦИНА = "Медицина"
    БИЗНЕС = "Бизнес"
    РЕМОНТ_ЖИЛЬЯ = "Ремонт жилья"
    РЕФИНАНСИРОВАНИЕ = "Рефинансирование"


class LoanGrade(str, Enum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"
    F = "F"
    G = "G"


class DefaultOnFile(str, Enum):
    ДА = "Да"
    НЕТ = "Нет"


class Region(str, Enum):
    МОСКВА = "МОСКВА"
    САНКТ_ПЕТЕРБУРГ = "САНКТ-ПЕТЕРБУРГ"
    МОСКОВСКАЯ_ОБЛАСТЬ = "МОСКОВСКАЯ_ОБЛАСТЬ"
    НОВОСИБИРСК = "НОВОСИБИРСК"
    ЕКАТЕРИНБУРГ = "ЕКАТЕРИНБУРГ"
    КАЗАНЬ = "КАЗАНЬ"
    НИЖНИЙ_НОВГОРОД = "НИЖНИЙ_НОВГОРОД"
    ЧЕЛЯБИНСК = "ЧЕЛЯБИНСК"
    ОМСК = "ОМСК"
    САМАРА = "САМАРА"
    КРАСНОДАР = "КРАСНОДАР"
    УРАЛ = "УРАЛ"
    СИБИРЬ = "СИБИРЬ"
    ДАЛЬНИЙ_ВОСТОК = "ДАЛЬНИЙ_ВОСТОК"
    ДРУГИЕ_РЕГИОНЫ = "ДРУГИЕ_РЕГИОНЫ"


class CreditApplicationRequest(BaseModel):
    person_age: int = Field(ge=18, le=100, description="Age in years")
    person_income: float = Field(ge=0, description="Annual income in RUB")
    person_home_ownership: str = Field(description="Home ownership status")
    person_emp_length: float = Field(ge=0, description="Employment length in years")
    loan_intent: str = Field(description="Purpose of the loan")
    loan_grade: str = Field(description="Loan grade (A-G)")
    loan_amnt: float = Field(ge=0, description="Loan amount in RUB")
    loan_int_rate: float = Field(ge=0, le=100, description="Interest rate percentage")
    cb_person_default_on_file: str = Field(description="Historical default flag")
    cb_person_cred_hist_length: int = Field(ge=0, description="Credit history length in years")
    region: str = Field(description="Russian region")

    @field_validator("person_home_ownership")
    @classmethod
    def validate_home_ownership(cls, v: str) -> str:
        valid = {"Собственное", "Аренда", "Ипотека", "Другое", "OWN", "RENT", "MORTGAGE", "OTHER"}
        if v not in valid:
            raise ValueError(f"Invalid person_home_ownership: {v}")
        return v

    @field_validator("loan_intent")
    @classmethod
    def validate_loan_intent(cls, v: str) -> str:
        valid = {
            "Личные нужды", "Образование", "Медицина", "Бизнес", "Ремонт жилья", "Рефинансирование",
            "PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"
        }
        if v not in valid:
            raise ValueError(f"Invalid loan_intent: {v}")
        return v

    @field_validator("loan_grade")
    @classmethod
    def validate_loan_grade(cls, v: str) -> str:
        valid = {"A", "B", "C", "D", "E", "F", "G"}
        if v not in valid:
            raise ValueError(f"Invalid loan_grade: {v}")
        return v

    @field_validator("cb_person_default_on_file")
    @classmethod
    def validate_default_on_file(cls, v: str) -> str:
        valid = {"Да", "Нет", "Y", "N"}
        if v not in valid:
            raise ValueError(f"Invalid cb_person_default_on_file: {v}")
        return v

    @field_validator("region")
    @classmethod
    def validate_region(cls, v: str) -> str:
        valid_regions = {
            "МОСКВА", "САНКТ-ПЕТЕРБУРГ", "МОСКОВСКАЯ_ОБЛАСТЬ", "НОВОСИБИРСК",
            "ЕКАТЕРИНБУРГ", "КАЗАНЬ", "НИЖНИЙ_НОВГОРОД", "ЧЕЛЯБИНСК", "ОМСК",
            "САМАРА", "КРАСНОДАР", "УРАЛ", "СИБИРЬ", "ДАЛЬНИЙ_ВОСТОК", "ДРУГИЕ_РЕГИОНЫ"
        }
        if v not in valid_regions:
            raise ValueError(f"Invalid region: {v}")
        return v

    def to_dict(self) -> dict:
        return self.model_dump()


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class CreditDecision(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"


class FeatureContribution(BaseModel):
    feature: str
    value: Optional[float] = None
    importance: float


class CreditApplicationResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    application_id: int
    probability_default: float = Field(ge=0, le=1)
    risk_level: RiskLevel
    credit_decision: CreditDecision
    model_version: str
    feature_contributions: list[FeatureContribution]
    loan_percent_income: Optional[float] = None


class ErrorResponse(BaseModel):
    success: bool = False
    error: str


class SuccessResponse(BaseModel):
    success: bool = True
    data: dict