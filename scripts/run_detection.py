#!/usr/bin/env python3
"""
Target Detection Pipeline - Entry Point

Runs first pass (candidate detection) and/or second pass (validation) 
based on the configured RUN_MODE.

Usage:
    python scripts/run_detection.py
    
Configure in src/target_detection/config.py:
    - RUN_MODE: 'first', 'second', or 'both'
    - PREVIEW_MODE: True for visual debugging, False for batch processing
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from target_detection.config import RUN_MODE
from target_detection.first_pass import run_first_pass
from target_detection.second_pass import run_second_pass


def main():
    """Run the detection pipeline based on RUN_MODE setting."""
    print(f"Run mode: {RUN_MODE}")


    if RUN_MODE == 'first':
        run_first_pass()
    elif RUN_MODE == 'second':
        run_second_pass()
    elif RUN_MODE == 'both':
        first_pass_results = run_first_pass()
        run_second_pass(first_pass_detections=first_pass_results)
    else:
        print(f"Unknown run mode: {RUN_MODE}")
        print("Valid options: 'first', 'second', 'both'")
        sys.exit(1)


if __name__ == "__main__":
    main()
