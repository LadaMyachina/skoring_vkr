/**
 * Application JavaScript for Credit Risk Scoring System
 */

// Form validation
document.addEventListener('DOMContentLoaded', function() {
    // Initialize form validation if on the application form page
    const form = document.getElementById('scoringForm');
    if (form) {
        initializeFormValidation(form);
    }
});

/**
 * Initialize form validation
 * @param {HTMLFormElement} form - The form element
 */
function initializeFormValidation(form) {
    const inputs = form.querySelectorAll('input, select');
    
    inputs.forEach(input => {
        input.addEventListener('blur', () => validateField(input));
        input.addEventListener('input', () => clearError(input));
    });

    form.addEventListener('submit', function(e) {
        let isValid = true;
        
        inputs.forEach(input => {
            if (!validateField(input)) {
                isValid = false;
            }
        });

        if (!isValid) {
            e.preventDefault();
            showFormError('Пожалуйста, исправьте ошибки в форме');
        }
    });
}

/**
 * Validate a single form field
 * @param {HTMLElement} field - The field to validate
 * @returns {boolean} - Whether the field is valid
 */
function validateField(field) {
    clearError(field);
    
    const value = field.value.trim();
    const fieldName = field.name;
    
    // Required field check
    if (field.required && !value) {
        showError(field, 'Это поле обязательно для заполнения');
        return false;
    }
    
    // Numeric field validation
    if (field.type === 'number' && value) {
        const numValue = parseFloat(value);
        
        if (isNaN(numValue)) {
            showError(field, 'Введите числовое значение');
            return false;
        }
        
        if (field.min && numValue < parseFloat(field.min)) {
            showError(field, `Минимальное значение: ${field.min}`);
            return false;
        }
        
        if (field.max && numValue > parseFloat(field.max)) {
            showError(field, `Максимальное значение: ${field.max}`);
            return false;
        }
        
        // Special validation for age
        if (fieldName === 'person_age' && (numValue < 18 || numValue > 100)) {
            showError(field, 'Возраст должен быть от 18 до 100 лет');
            return false;
        }
        
        // Special validation for income
        if (fieldName === 'person_income' && numValue < 0) {
            showError(field, 'Доход не может быть отрицательным');
            return false;
        }
        
        // Special validation for loan amount
        if (fieldName === 'loan_amnt' && numValue < 1000) {
            showError(field, 'Минимальная сумма кредита: 1000 руб.');
            return false;
        }
    }
    
    return true;
}

/**
 * Show error message for a field
 * @param {HTMLElement} field - The field with error
 * @param {string} message - Error message
 */
function showError(field, message) {
    clearError(field);
    
    field.classList.add('error');
    
    const errorDiv = document.createElement('div');
    errorDiv.className = 'error-message';
    errorDiv.textContent = message;
    
    field.parentNode.appendChild(errorDiv);
}

/**
 * Clear error for a field
 * @param {HTMLElement} field - The field to clear error from
 */
function clearError(field) {
    field.classList.remove('error');
    
    const errorDiv = field.parentNode.querySelector('.error-message');
    if (errorDiv) {
        errorDiv.remove();
    }
}

/**
 * Show form-level error message
 * @param {string} message - Error message
 */
function showFormError(message) {
    // Remove existing error
    const existingError = document.querySelector('.form-error');
    if (existingError) {
        existingError.remove();
    }
    
    // Create and show new error
    const errorDiv = document.createElement('div');
    errorDiv.className = 'form-error';
    errorDiv.textContent = message;
    
    const form = document.getElementById('scoringForm');
    form.insertBefore(errorDiv, form.firstChild);
    
    // Auto-remove after 5 seconds
    setTimeout(() => {
        errorDiv.remove();
    }, 5000);
}

/**
 * Format currency value
 * @param {number} value - Value to format
 * @returns {string} - Formatted currency string
 */
function formatCurrency(value) {
    return new Intl.NumberFormat('ru-RU', {
        style: 'currency',
        currency: 'RUB',
        minimumFractionDigits: 0,
        maximumFractionDigits: 0
    }).format(value);
}

/**
 * Format percentage value
 * @param {number} value - Value to format (0-1)
 * @returns {string} - Formatted percentage string
 */
function formatPercentage(value) {
    return (value * 100).toFixed(2) + '%';
}

/**
 * Debounce function
 * @param {Function} func - Function to debounce
 * @param {number} wait - Wait time in milliseconds
 * @returns {Function} - Debounced function
 */
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

// Add CSS for error states
const style = document.createElement('style');
style.textContent = `
    .error {
        border-color: #dc3545 !important;
        background-color: #fff8f8;
    }
    
    .error-message {
        color: #dc3545;
        font-size: 0.85rem;
        margin-top: 0.25rem;
    }
    
    .form-error {
        background: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 4px;
        margin-bottom: 1rem;
        border: 1px solid #f5c6cb;
    }
`;
document.head.appendChild(style);

console.log('Credit Risk Scoring System - JavaScript loaded');
