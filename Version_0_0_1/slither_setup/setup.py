from setuptools import setup, find_packages

setup(
    name="slither_setup",
    version="1.0.0",  # Updated version
    author="Rafsan Jany",
    author_email="rafsanjany1213@gmail.com",
    description="A modular signal processing library .",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/RafsanJany-UST/SigPy",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "scipy",
        "matplotlib"
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent"
    ],
    python_requires='>=3.7',
    project_urls={
        "Documentation": "https://github.com/RafsanJany-UST/SigPy",
        "Source": "https://github.com/RafsanJany-UST/SigPy",
        "Bug Tracker": "https://github.com/RafsanJany-UST/SigPy/issues",
    },
)
