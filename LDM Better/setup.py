from setuptools import setup, find_packages

setup(
    name="ldm_dp",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy",
        "scikit-learn",
        "matplotlib",
        "pillow",
        "opencv-python",
        "tqdm",
        "opacus",
        "efficientnet-pytorch",
        "scipy",
    ],
    python_requires=">=3.8",
)