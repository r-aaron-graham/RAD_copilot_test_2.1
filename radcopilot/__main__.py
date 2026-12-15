"""Launch the local app only after parsing command-line options."""

import argparse

from .main import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the local RadCopilot prototype.")
    parser.parse_args()
    raise SystemExit(run())
