# Contributing to JobKingoAI

Contributions are welcome! Here is how to get started:

1. Fork the repository and create a feature branch:
   ```bash
   git checkout -b feat/your-feature
   ```
2. Set up a local virtual environment and install dev dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows CMD: .venv\Scripts\activate.bat
   pip install -e ".[dev]"
   ```
3. Run the test suite before submitting a pull request:
   ```bash
   PYTHONPATH=src pytest -v
   ```
4. Keep code clean, cross-platform (macOS, Linux, Windows CMD), and covered by tests.
