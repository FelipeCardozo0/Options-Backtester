"""
Setup script for Options Backtesting Framework.
"""

from setuptools import setup, find_packages

# Read README file
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip()
                    and not line.startswith("#")]

setup(
    name="options-backtester",
    version="1.0.0",
    author="Options Backtester Team",
    author_email="contact@optionsbacktester.com",
    description="A comprehensive Python framework for options trading strategy backtesting and analysis",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/options-backtester",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Financial and Insurance Industry",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Office/Business :: Financial :: Investment",
        "Topic :: Scientific/Engineering :: Mathematics",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "pre-commit>=2.20.0",
        ],
        "docs": [
            "sphinx>=5.0.0",
            "sphinx-rtd-theme>=1.0.0",
            "nbsphinx>=0.8.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "options-backtest=example_usage:main",
        ],
    },
    include_package_data=True,
    package_data={
        "options_backtester": ["*.yaml", "*.yml"],
    },
    keywords="options trading backtesting quantitative finance derivatives black-scholes greeks",
    project_urls={
        "Bug Reports": "https://github.com/your-username/options-backtester/issues",
        "Source": "https://github.com/your-username/options-backtester",
        "Documentation": "https://github.com/your-username/options-backtester/blob/main/README.md",
    },
)

