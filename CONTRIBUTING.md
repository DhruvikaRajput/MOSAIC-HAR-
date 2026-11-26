# Contributing to OPPORTUNITY++ Activity Recognition Studio

Thank you for your interest in contributing!

## Development Setup

1. Ensure Python 3.10+ and Node.js 20+ are installed.
2. Place the OPPORTUNITY++ dataset inside `data/opportunity++/Opportunity++` (or `dataset/Opportunity++`) and configure `backend/.env` from `backend/.env.example`.
3. Never commit raw dataset files, `.env` files, or large binary `.joblib` model artifacts.

## Running Checks Before Submitting a PR

### Backend Tests
```powershell
cd backend
pytest -v
```

### Frontend Type Check & Production Build
```powershell
cd frontend
npm run lint
npm run build
```

## Coding Standards

- Preserve leakage-free splitting: never compute scalers, imputers, or feature selection across train+test combined.
- Keep functions modular and typed (Pydantic schemas in Python, strict TypeScript in React).
- Document any new ML features, hyperparameters, or experiments in `docs/`.
