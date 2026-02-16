"""
Configuration settings for the Candidate Qualification Analyzer.
"""

import os
from typing import Dict, Any


class Config:
    """
    Configuration class for the Candidate Qualification Analyzer.
    Contains all configurable parameters for the application.
    """
    
    # Data configuration
    DATASET_PATH = os.getenv(
        'DATASET_PATH', 
        os.path.join(os.path.dirname(__file__), 'assets', 'candidate_profiles.csv')
    )
    
    # Model configuration
    MODEL_CONFIG = {
        'vectorizer_max_features': int(os.getenv('VECTORIZER_MAX_FEATURES', '1500')),
        'vectorizer_ngram_range': tuple(map(int, os.getenv('VECTORIZER_NGRAM_RANGE', '1,2').split(','))),
        'test_size': float(os.getenv('TEST_SIZE', '0.2')),
        'random_state': int(os.getenv('RANDOM_STATE', '42')),
    }
    
    # Text processing configuration
    TEXT_PROCESSOR_CONFIG = {
        'min_token_length': int(os.getenv('MIN_TOKEN_LENGTH', '2')),
        'remove_stopwords': os.getenv('REMOVE_STOPWORDS', 'true').lower() == 'true',
        'lemmatize_tokens': os.getenv('LEMMATIZE_TOKENS', 'true').lower() == 'true',
    }
    
    # Performance configuration
    PERFORMANCE_CONFIG = {
        'cross_validation_folds': int(os.getenv('CV_FOLDS', '5')),
        'enable_early_stopping': os.getenv('EARLY_STOPPING', 'false').lower() == 'true',
        'max_iterations': int(os.getenv('MAX_ITERATIONS', '1000')),
    }
    
    # UI/Web configuration
    WEB_CONFIG = {
        'port': int(os.getenv('PORT', '8501')),
        'host': os.getenv('HOST', 'localhost'),
        'debug': os.getenv('DEBUG', 'false').lower() == 'true',
    }
    
    # Logging configuration
    LOGGING_CONFIG = {
        'level': os.getenv('LOG_LEVEL', 'INFO'),
        'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        'file_path': os.getenv('LOG_FILE', 'cqa.log'),
    }
    
    @classmethod
    def get_config(cls, section: str) -> Dict[str, Any]:
        """
        Get configuration for a specific section.
        
        Args:
            section: Name of the configuration section (e.g., 'MODEL_CONFIG', 'TEXT_PROCESSOR_CONFIG')
            
        Returns:
            Dictionary containing configuration for the specified section
        """
        if hasattr(cls, section):
            return getattr(cls, section)
        else:
            raise ValueError(f"Configuration section '{section}' not found")
    
    @classmethod
    def update_config(cls, section: str, updates: Dict[str, Any]):
        """
        Update configuration for a specific section.
        
        Args:
            section: Name of the configuration section to update
            updates: Dictionary containing updates to apply
        """
        if hasattr(cls, section):
            current_config = getattr(cls, section)
            if isinstance(current_config, dict):
                current_config.update(updates)
            else:
                setattr(cls, section, updates)
        else:
            raise ValueError(f"Configuration section '{section}' not found")


# Global configuration instance
config = Config()