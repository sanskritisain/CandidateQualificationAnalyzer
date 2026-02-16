"""
Setup script for the Candidate Qualification Analyzer package.
"""

from setuptools import setup, find_packages


with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="candidate-qualification-analyzer",
    version="1.0.0",
    author="Sanskriti",
    author_email="sanskriti@example.com",
    description="AI-powered system for automated resume screening and candidate qualification assessment",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/sanskriti/candidate-qualification-analyzer",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Human Resources",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "candidate-analyzer=cqa.cli:main",
        ],
    },
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "flake8>=3.8.0",
            "black>=21.0",
            "mypy>=0.800",
        ],
    },
    keywords="nlp, machine-learning, resume-screening, hr-tech, recruitment",
    project_urls={
        "Bug Reports": "https://github.com/sanskriti/candidate-qualification-analyzer/issues",
        "Source": "https://github.com/sanskriti/candidate-qualification-analyzer",
    },
)