"""
Visualization utilities for the Candidate Qualification Analyzer.
Generates plots and charts for data analysis and model insights.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import pandas as pd
import numpy as np
import logging
from typing import Optional


class Visualizer:
    """
    Handles data visualization and chart generation for candidate profile analysis.
    """
    
    def __init__(self):
        """
        Initialize the visualizer.
        """
        self.logger = logging.getLogger(__name__)
        
        # Set up plotting styles
        plt.style.use('default')
        sns.set_palette("husl")
    
    def plot_category_distribution(self, data: pd.DataFrame, save_path: Optional[str] = None):
        """
        Plot the distribution of candidate categories.
        
        Args:
            data: DataFrame containing the candidate data
            save_path: Optional path to save the plot
        """
        try:
            # Create matplotlib figure
            fig, ax = plt.subplots(1, 2, figsize=(20, 10))
            
            # Count plot
            sns.countplot(y="Category", data=data, ax=ax[0])
            ax[0].set_title("Distribution of Candidate Categories", fontsize=14, fontweight='bold')
            ax[0].set_xlabel("Count", fontsize=12)
            ax[0].set_ylabel("Category", fontsize=12)
            
            # Pie chart
            category_counts = data['Category'].value_counts()
            colors = plt.cm.Set3(np.linspace(0, 1, len(category_counts)))
            wedges, texts, autotexts = ax[1].pie(
                category_counts.values, 
                labels=category_counts.index, 
                autopct='%1.1f%%', 
                startangle=90,
                colors=colors
            )
            ax[1].set_title("Category Distribution (Pie Chart)", fontsize=14, fontweight='bold')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"Category distribution plot saved to {save_path}")
            else:
                plt.show()
                
        except Exception as e:
            self.logger.error(f"Error creating category distribution plot: {str(e)}")
    
    def generate_word_cloud(self, data: pd.DataFrame, save_path: Optional[str] = None):
        """
        Generate a word cloud from the candidate profiles.
        
        Args:
            data: DataFrame containing the candidate data
            save_path: Optional path to save the word cloud
        """
        try:
            # Combine all resume text
            all_text = ' '.join(data['Resume'].fillna('').astype(str).tolist())
            
            # Generate word cloud
            wordcloud = WordCloud(
                width=800, 
                height=400, 
                background_color='white',
                max_words=100,
                colormap='viridis'
            ).generate(all_text)
            
            # Create plot
            plt.figure(figsize=(15, 8))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis('off')
            plt.title('Most Frequent Words in Candidate Profiles', fontsize=16, fontweight='bold', pad=20)
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"Word cloud saved to {save_path}")
            else:
                plt.show()
                
        except Exception as e:
            self.logger.error(f"Error generating word cloud: {str(e)}")
    
    def plot_model_performance(self, performance_data: dict, save_path: Optional[str] = None):
        """
        Plot model performance comparison.
        
        Args:
            performance_data: Dictionary with model names and scores
            save_path: Optional path to save the plot
        """
        try:
            # Prepare data for plotting
            model_names = list(performance_data.keys())
            scores = list(performance_data.values())
            
            # Create bar plot
            plt.figure(figsize=(12, 6))
            bars = plt.bar(model_names, scores, color=['skyblue', 'lightgreen', 'salmon', 'gold', 'plum'])
            
            # Add value labels on bars
            for bar, score in zip(bars, scores):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
            
            plt.title('Model Performance Comparison', fontsize=16, fontweight='bold')
            plt.xlabel('Model', fontsize=12)
            plt.ylabel('Accuracy Score', fontsize=12)
            plt.ylim(0, 1)
            plt.xticks(rotation=45)
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"Model performance plot saved to {save_path}")
            else:
                plt.show()
                
        except Exception as e:
            self.logger.error(f"Error creating model performance plot: {str(e)}")
    
    def create_interactive_category_plot(self, data: pd.DataFrame):
        """
        Create an interactive category distribution plot using Plotly.
        
        Args:
            data: DataFrame containing the candidate data
        """
        try:
            # Prepare data
            category_counts = data['Category'].value_counts().reset_index()
            category_counts.columns = ['Category', 'Count']
            
            # Create interactive bar chart
            fig = px.bar(
                category_counts, 
                x='Count', 
                y='Category', 
                orientation='h',
                title='Interactive Candidate Category Distribution',
                labels={'Count': 'Number of Candidates', 'Category': 'Job Category'},
                color='Count',
                color_continuous_scale='viridis'
            )
            
            fig.update_layout(
                title_font_size=20,
                xaxis_title_font_size=14,
                yaxis_title_font_size=14,
                showlegend=False
            )
            
            fig.show()
            
        except Exception as e:
            self.logger.error(f"Error creating interactive plot: {str(e)}")
    
    def plot_prediction_confidence(self, predictions: list, save_path: Optional[str] = None):
        """
        Plot the distribution of prediction confidences.
        
        Args:
            predictions: List of prediction dictionaries with confidence scores
            save_path: Optional path to save the plot
        """
        try:
            confidences = [pred.get('confidence', 0) for pred in predictions]
            
            plt.figure(figsize=(10, 6))
            plt.hist(confidences, bins=20, edgecolor='black', alpha=0.7, color='lightblue')
            plt.title('Distribution of Prediction Confidence Scores', fontsize=16, fontweight='bold')
            plt.xlabel('Confidence Score', fontsize=12)
            plt.ylabel('Frequency', fontsize=12)
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"Confidence distribution plot saved to {save_path}")
            else:
                plt.show()
                
        except Exception as e:
            self.logger.error(f"Error creating confidence plot: {str(e)}")
    
    def create_skill_heatmap(self, skills_data: dict, save_path: Optional[str] = None):
        """
        Create a heatmap showing skill frequencies by category.
        
        Args:
            skills_data: Dictionary with category-skill frequency data
            save_path: Optional path to save the plot
        """
        try:
            # This is a placeholder - in a real implementation you'd prepare actual skill data
            # For now, let's create a sample heatmap based on the categories
            
            # Validate input data
            if not isinstance(skills_data, dict):
                raise ValueError('skills_data must be a dictionary')
            categories = list(set(skills_data.keys())) if skills_data else []
            
            if not categories:
                self.logger.warning("No categories provided for skill heatmap")
                return
            
            # Create a sample correlation matrix
            sample_data = np.random.rand(len(categories), len(categories))
            mask = np.triu(np.ones_like(sample_data, dtype=bool))
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(
                sample_data, 
                annot=True, 
                fmt=".2f", 
                cmap='RdYlGn', 
                center=0.5,
                square=True,
                xticklabels=categories[:len(sample_data)],  # Match dimensions
                yticklabels=categories[:len(sample_data)]
            )
            
            plt.title('Skill Correlation Heatmap (Sample)', fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"Skill heatmap saved to {save_path}")
            else:
                plt.show()
                
        except Exception as e:
            self.logger.error(f"Error creating skill heatmap: {str(e)}")