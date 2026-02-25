#!/usr/bin/env python3
"""
Test runner script for THeGraL-AD model optimization.

This script provides convenient commands to run different types of tests
with appropriate configurations.
"""

import sys
import subprocess
import argparse
from pathlib import Path


def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        return True
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Command failed with exit code {e.returncode}")
        print("STDOUT:", e.stdout)
        print("STDERR:", e.stderr)
        return False


def main():
    parser = argparse.ArgumentParser(description="Run THeGraL-AD model tests")
    parser.add_argument("--type", choices=["unit", "property", "integration", "all"], 
                       default="all", help="Type of tests to run")
    parser.add_argument("--fast", action="store_true", 
                       help="Run tests with reduced examples for faster execution")
    parser.add_argument("--coverage", action="store_true", 
                       help="Generate coverage report")
    parser.add_argument("--gpu", action="store_true", 
                       help="Include GPU tests (requires CUDA)")
    parser.add_argument("--verbose", "-v", action="store_true", 
                       help="Verbose output")
    
    args = parser.parse_args()
    
    # Base pytest command
    cmd = ["python", "-m", "pytest"]
    
    # Add verbosity
    if args.verbose:
        cmd.append("-v")
    
    # Add coverage if requested
    if args.coverage:
        cmd.extend(["--cov=models", "--cov-report=html", "--cov-report=term"])
    
    # Configure Hypothesis profile for fast execution
    if args.fast:
        cmd.extend(["--hypothesis-profile=fast"])
    
    # Select test types
    if args.type == "unit":
        cmd.extend(["-m", "unit"])
    elif args.type == "property":
        cmd.extend(["-m", "property"])
    elif args.type == "integration":
        cmd.extend(["-m", "integration"])
    elif args.type == "all":
        pass  # Run all tests
    
    # Include GPU tests if requested
    if args.gpu:
        cmd.extend(["-m", "not slow or gpu"])
    else:
        cmd.extend(["-m", "not gpu"])
    
    # Add test directory
    cmd.append("tests/")
    
    # Run the tests
    success = run_command(cmd, f"Running {args.type} tests")
    
    if success:
        print(f"\n✅ {args.type.capitalize()} tests completed successfully!")
        
        if args.coverage:
            print("\n📊 Coverage report generated in htmlcov/index.html")
    else:
        print(f"\n❌ {args.type.capitalize()} tests failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()