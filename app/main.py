"""Launch the frontend and API together: python -m app.main."""

import argparse

import uvicorn


def main():
    parser = argparse.ArgumentParser(description="ChangeGuard web workspace")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    uvicorn.run("app.web:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
