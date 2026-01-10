#!/usr/bin/env python3
"""
Run detection with line profiler for detailed performance analysis.

Usage:
    kernprof -l -v scripts/profile_detection.py
    
Or to just view results:
    python -m line_profiler profile_detection.py.lprof
"""

import builtins
import sys
from pathlib import Path


def main():
    """Run the detection pipeline with profiling."""
    # Add src to path for imports
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

    # Import line_profiler's profile decorator
    try:
        from line_profiler import profile
    except ImportError:
        # Fallback: no-op decorator if line_profiler not installed
        def profile(func):
            return func

    # Patch the profile decorator into the modules BEFORE importing them
    builtins.profile = profile

    from target_detection.config import RUN_MODE
    from target_detection.first_pass import run_first_pass
    from target_detection.second_pass import run_second_pass

    print(f"Run mode: {RUN_MODE}")
    print("Running with line_profiler enabled...")
    print("Hint: Run with 'kernprof -l -v scripts/profile_detection.py' for results\n")

    if RUN_MODE == 'first':
        run_first_pass()
    elif RUN_MODE == 'second':
        run_second_pass()
    elif RUN_MODE == 'both':
        first_pass_results = run_first_pass()
        run_second_pass(first_pass_detections=first_pass_results)
    else:
        print(f"Unknown run mode: {RUN_MODE}")
        sys.exit(1)


if __name__ == "__main__":
    main()
