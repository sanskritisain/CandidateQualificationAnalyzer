"""
Data loader module for the Candidate Qualification Analyzer.
Handles loading and initial validation of candidate profile data.
"""

import pandas as pd
import logging
from typing import Optional


class DataLoader:
    """
    Handles loading and basic validation of candidate profile datasets.
    """
    
    def __init__(self, dataset_path: str):
        """
        Initialize the data loader with dataset path.
        
        Args:
            dataset_path: Path to the candidate profiles CSV file
        """
        self.dataset_path = dataset_path
        self.logger = logging.getLogger(__name__)
    
    def load_data(self) -> pd.DataFrame:
        """
        Load the candidate profile dataset from CSV file.
        
        Returns:
            DataFrame containing the loaded data
            
        Raises:
            FileNotFoundError: If the dataset file is not found
            ValueError: If the dataset doesn't contain required columns
        """
        try:
            self.logger.info(f"Loading dataset from: {self.dataset_path}")
            data = pd.read_csv(self.dataset_path, encoding='utf-8')
            
            # Validate required columns
            required_columns = ['Resume', 'Category']
            missing_columns = [col for col in required_columns if col not in data.columns]
            
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")
            
            self.logger.info(f"Dataset loaded successfully. Shape: {data.shape}")
            self.logger.info(f"Categories found: {sorted(data['Category'].unique())}")
            
            return data
            
        except FileNotFoundError:
            self.logger.error(f"Dataset file not found: {self.dataset_path}")
            raise
        except UnicodeDecodeError:
            # Try loading with different encoding
            self.logger.warning("UTF-8 encoding failed, trying ISO-8859-1...")
            data = pd.read_csv(self.dataset_path, encoding='ISO-8859-1')
            
            # Validate required columns
            required_columns = ['Resume', 'Category']
            missing_columns = [col for col in required_columns if col not in data.columns]
            
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")
                
            self.logger.info(f"Dataset loaded successfully with alternative encoding. Shape: {data.shape}")
            return data