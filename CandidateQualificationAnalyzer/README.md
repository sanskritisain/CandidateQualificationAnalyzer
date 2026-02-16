# Candidate Qualification Analyzer

An advanced AI-powered system for automated resume screening and candidate qualification assessment. This application leverages machine learning algorithms to efficiently categorize and evaluate candidate profiles, helping organizations streamline their recruitment process.

## 🚀 Features

- **Automated Resume Classification**: Automatically categorizes resumes into relevant job categories
- **Multi-Model Approach**: Utilizes ensemble of machine learning models for optimal accuracy
- **Web Interface**: User-friendly Streamlit-based interface for easy interaction
- **Batch Processing**: Process multiple resumes simultaneously
- **Skill Extraction**: Identifies and extracts key skills from resumes
- **Performance Analytics**: Comprehensive model evaluation and visualization
- **Confidence Scoring**: Provides confidence levels for each classification

## 🛠️ Tech Stack

- **Python 3.8+**: Core programming language
- **Pandas**: Data manipulation and analysis
- **Scikit-learn**: Machine learning algorithms
- **SpaCy**: Advanced NLP operations
- **Streamlit**: Web application framework
- **Plotly/Matplotlib**: Interactive visualizations
- **NLTK**: Natural language processing

## 📋 Prerequisites

- Python 3.8 or higher
- pip package manager

## 📦 Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/CandidateQualificationAnalyzer.git
cd CandidateQualificationAnalyzer
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download spaCy English model (optional but recommended):
```bash
python -m spacy download en_core_web_sm
```

## 🏃‍♂️ Running the Application

### Web Interface (Recommended)
```bash
streamlit run web_app.py
```

### Command Line Interface
```bash
python src/main.py
```

## 📊 Dataset Format

The application expects a CSV file with the following columns:
- `Resume`: Contains the raw resume text
- `Category`: Contains the job category label

## 🔧 Usage

### Training Models
1. Upload your candidate dataset via the web interface
2. Click "Load & Train Models" to train the ML models
3. Wait for the training process to complete

### Analyzing Individual Resumes
1. Paste a resume text in the input area
2. Click "Analyze Resume"
3. View the predicted category, confidence score, and extracted skills

### Batch Processing
1. Upload multiple TXT files containing resumes
2. Click "Process Batch Resumes"
3. Download results as CSV

## 🏗️ Project Structure

```
CandidateQualificationAnalyzer/
│
├── src/                           # Source code
│   ├── main.py                   # Main application entry point
│   ├── models/                   # ML model implementations
│   │   └── resume_classifier.py
│   ├── utils/                    # Utility functions
│   │   └── text_processor.py
│   ├── data/                     # Data handling modules
│   │   └── dataloader.py
│   └── visualization/            # Visualization utilities
│       └── plots.py
├── assets/                       # Data files and resources
├── tests/                        # Test files
├── web_app.py                    # Streamlit web application
├── requirements.txt              # Dependencies
└── README.md                     # Documentation
```

## 🧪 Model Architecture

The system employs multiple machine learning models for optimal performance:
- **Random Forest**: Ensemble method for robust classification
- **Gradient Boosting**: Sequential model improvement
- **Support Vector Machine**: Effective for high-dimensional data
- **Naive Bayes**: Fast probabilistic classifier
- **Logistic Regression**: Linear classification baseline

The system automatically selects the best performing model based on validation metrics.

## 📈 Performance Metrics

The application provides detailed performance analysis including:
- Accuracy scores for each model
- Classification reports with precision, recall, and F1-score
- Confusion matrices
- Cross-validation scores

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For support, please open an issue in the GitHub repository or contact the development team.

---

Made with ❤️ for efficient recruitment processes