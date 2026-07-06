#!/usr/bin/env python3
"""
OpenReviewer — Data Preparation Agent Entry Point

Usage:
  python run_data_prep.py                          # run all 4 stages
  python run_data_prep.py --stages 1,2             # only metadata + review parsing
  python run_data_prep.py --stages 3               # only fetch papers from APIs
  python run_data_prep.py --stages 4               # only build training data (uses cache)
  python run_data_prep.py --stages 3 --force-refetch   # re-fetch from APIs
"""

import argparse
import sys
import os

# Allow running from project root
sys.path.insert(0, os.path.dirname(__file__))


def main():
    parser = argparse.ArgumentParser(
        description="OpenReviewer Data Preparation Agent"
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to config YAML (default: config/config.yaml)",
    )
    parser.add_argument(
        "--stages",
        default="1,2,3,4",
        help="Comma-separated list of stages to run (default: 1,2,3,4)",
    )
    parser.add_argument(
        "--force-refetch",
        action="store_true",
        help="Re-fetch papers from APIs even if cached",
    )
    args = parser.parse_args()

    stages = [int(s.strip()) for s in args.stages.split(",") if s.strip()]

    from agents.data_prep.pipeline import run
    run(
        config_path=args.config,
        stages=stages,
        force_refetch=args.force_refetch,
    )


if __name__ == "__main__":
    main()
