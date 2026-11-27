"""Setup script for ChangeGuard - fallback for older pip versions."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="changeguard",
    version="0.5.0",
    author="ChangeGuard Team",
    author_email="changeguard@example.com",
    description="Explainable regression test selection for Python repositories",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/rishicr070-cell/ChangeGuard",
    packages=find_packages(include=["changeguard*", "app*"]),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Software Development :: Testing",
        "Topic :: Software Development :: Quality Assurance",
    ],
    python_requires=">=3.10",
    install_requires=[
        "pytest>=8.0",
        "scikit-learn>=1.4",
        "datasets>=3.0",
        "joblib>=1.3",
        "numpy>=1.24",
        "pandas>=2.0",
    ],
    extras_require={
        "dev": [
            "pytest-cov>=4.1",
            "httpx>=0.27",
            "coverage>=7.0",
            "lightgbm>=4.0",
            "torch>=2.0",
            "torch-geometric>=2.4",
            "transformers>=4.30",
            "fastapi>=0.100",
            "pydantic>=2.0",
            "uvicorn>=0.23",
        ],
        "gnn": [
            "torch>=2.0",
            "torch-geometric>=2.4",
        ],
        "embeddings": [
            "transformers>=4.30",
            "torch>=2.0",
        ],
        "ltr": [
            "lightgbm>=4.0",
        ],
        "api": [
            "fastapi>=0.100",
            "pydantic>=2.0",
            "uvicorn>=0.23",
        ],
        "ui": [
            "fastapi>=0.100",
            "pydantic>=2.0",
            "uvicorn>=0.23",
        ],
        "all": [
            "pytest-cov>=4.1",
            "httpx>=0.27",
            "coverage>=7.0",
            "lightgbm>=4.0",
            "torch>=2.0",
            "torch-geometric>=2.4",
            "transformers>=4.30",
            "fastapi>=0.100",
            "pydantic>=2.0",
            "uvicorn>=0.23",
        ],
    },
    entry_points={
        "console_scripts": [
            "changeguard=changeguard.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "changeguard": ["py.typed"],
        "app": ["static/*"],
    },
    zip_safe=False,
)
