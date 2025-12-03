#!/usr/bin/env python3
"""
Plotting script for distributed SpGEMM performance results.
Generates:
1. Strong scaling plot (1, 2, 4 GPUs) with cuSPARSE baseline
2. Runtime breakdown plot for 4 GPU case
"""

import re
import glob
import os
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict


def parse_timing_file(filepath):
    """
    Parse a timing output file to extract phase times for each process.
    Returns dict: {process_id: {phase_name: time_ms}}
    """
    timings = defaultdict(dict)

    with open(filepath, 'r') as f:
        content = f.read()

    # Pattern to match: <[process X]>[phase_name] Y.ZZZZZZ ms
    pattern = r'<\[process (\d+)\]>\[(\w+)\]\s+([\d.]+)\s+ms'
    matches = re.findall(pattern, content)

    for process_id, phase_name, time_str in matches:
        process_id = int(process_id)
        time_ms = float(time_str)
        timings[process_id][phase_name] = time_ms

    return timings


def parse_cusparse_file(filepath):
    """
    Parse cuSPARSE timing file to extract cusparse_spgemm time.
    Returns time in milliseconds.
    """
    with open(filepath, 'r') as f:
        content = f.read()

    # Pattern to match: <Timer>[cusparse_spgemm] X.ZZZZZZ ms
    pattern = r'<Timer>\[cusparse_spgemm\]\s+([\d.]+)\s+ms'
    match = re.search(pattern, content)

    if match:
        return float(match.group(1))
    return None


def compute_total_time(timings):
    """
    Compute total time by summing all phases for each process,
    then taking the maximum across all processes.
    """
    process_totals = []
    for process_id, phases in timings.items():
        total = sum(phases.values())
        process_totals.append(total)

    return max(process_totals) if process_totals else 0


def plot_strong_scaling(results_dir='./results'):
    """
    Create strong scaling plot with log2 x-axis and log10 y-axis.
    """
    # Find all result files
    gpu_counts = [1, 2, 4]
    times = {}
    matrix_name = None

    # Parse distributed SpGEMM results
    for ngpus in gpu_counts:
        pattern = os.path.join(results_dir, f'*_{ngpus}.out')
        files = glob.glob(pattern)

        if files:
            # Assume one matrix per GPU count for now
            for filepath in files:
                # Extract matrix name from filename
                if matrix_name is None:
                    filename = os.path.basename(filepath)
                    matrix_name = filename.rsplit('_', 1)[0]  # Remove _X.out suffix

                timings = parse_timing_file(filepath)
                total_time = compute_total_time(timings)
                times[ngpus] = total_time

    # Parse cuSPARSE baseline
    cusparse_pattern = os.path.join(results_dir, '*_cusparse.out')
    cusparse_files = glob.glob(cusparse_pattern)
    cusparse_time = None

    if cusparse_files:
        # Extract matrix name from cusparse file if not already set
        if matrix_name is None:
            filename = os.path.basename(cusparse_files[0])
            matrix_name = filename.rsplit('_', 1)[0]  # Remove _cusparse.out suffix
        cusparse_time = parse_cusparse_file(cusparse_files[0])

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot distributed SpGEMM
    gpu_counts_sorted = sorted(times.keys())
    times_sorted = [times[n] for n in gpu_counts_sorted]

    ax.plot(gpu_counts_sorted, times_sorted, 'o-', linewidth=2, markersize=8,
            label='Persistent Kernel', color='blue')

    # Plot cuSPARSE baseline
    if cusparse_time is not None:
        ax.axhline(y=cusparse_time, linestyle='--', linewidth=2, color='red',
                   label='cuSPARSE (1 GPU)')

    # Add ideal scaling line
    if times_sorted and gpu_counts_sorted:
        # Use the 1 GPU time as baseline, or the first available time
        if 1 in times:
            baseline_time = times[1]
        else:
            baseline_time = times_sorted[0] * gpu_counts_sorted[0]  # Estimate from first point

        ideal_times = [baseline_time / n for n in gpu_counts_sorted]
        ax.plot(gpu_counts_sorted, ideal_times, ':', linewidth=2, color='gray',
                label='Ideal Scaling', alpha=0.7)

    # Set log scales
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')

    # Set x-axis ticks to show actual GPU counts
    ax.set_xticks(gpu_counts_sorted)
    ax.set_xticklabels(gpu_counts_sorted)

    # Labels and formatting
    ax.set_xlabel('Number of GPUs', fontsize=12)
    ax.set_ylabel('Time (ms)', fontsize=12)
    title = f'Strong Scaling -- {matrix_name}' if matrix_name else 'Strong Scaling'
    ax.set_title(title)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('strong_scaling.png', dpi=300, bbox_inches='tight')
    print(f"Saved strong_scaling.png")

    return fig


def plot_runtime_breakdown(results_dir='./results'):
    """
    Create stacked bar plot showing runtime breakdown for 4 GPU case.
    One bar per process, showing all phases stacked.
    """
    # Find 4 GPU result files
    pattern = os.path.join(results_dir, '*_4.out')
    files = glob.glob(pattern)

    if not files:
        print("No 4 GPU result files found!")
        return None

    # Parse the first matching file
    filepath = files[0]
    timings = parse_timing_file(filepath)

    # Extract matrix name from filename
    filename = os.path.basename(filepath)
    matrix_name = filename.rsplit('_', 1)[0]  # Remove _4.out suffix

    # Get all unique phases (should be consistent across processes)
    all_phases = set()
    for phases in timings.values():
        all_phases.update(phases.keys())

    # Sort phases for consistent ordering
    phase_order = sorted(all_phases)

    # Prepare data for stacked bar plot
    process_ids = sorted(timings.keys())
    num_processes = len(process_ids)

    # Create data matrix: rows = phases, cols = processes
    data = np.zeros((len(phase_order), num_processes))

    for col_idx, process_id in enumerate(process_ids):
        for row_idx, phase in enumerate(phase_order):
            data[row_idx, col_idx] = timings[process_id].get(phase, 0)

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))

    # Pastel color scheme for phases
    pastel_colors = [
        '#FFB3BA',  # light pink
        '#FFDFBA',  # light orange
        '#FFFFBA',  # light yellow
        '#BAFFC9',  # light green
        '#BAE1FF',  # light blue
        '#E0BBE4',  # light purple
        '#FFDFD3',  # light peach
        '#D4F1F4',  # light cyan
    ]
    # Extend with more colors if needed
    while len(pastel_colors) < len(phase_order):
        pastel_colors.extend(pastel_colors)
    colors = pastel_colors[:len(phase_order)]

    # Create stacked bars
    x_positions = np.arange(num_processes)
    bottom = np.zeros(num_processes)

    for idx, phase in enumerate(phase_order):
        values = data[idx, :]
        ax.bar(x_positions, values, bottom=bottom, label=phase,
               color=colors[idx], edgecolor='black', linewidth=0.5)
        bottom += values

    # Labels and formatting
    ax.set_xlabel('GPU / Process ID', fontsize=12)
    ax.set_ylabel('Time (ms)', fontsize=12)
    title = f'Runtime Breakdown (4 GPUs) -- {matrix_name}'
    ax.set_title(title)
    ax.set_xticks(x_positions)
    ax.set_xticklabels([f'GPU {i}' for i in process_ids])
    ax.legend(title='Phase', fontsize=10, title_fontsize=11)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('runtime_breakdown_4gpu.png', dpi=300, bbox_inches='tight')
    print(f"Saved runtime_breakdown_4gpu.png")

    return fig


def main():
    """Main function to generate all plots."""
    results_dir = './results'

    if not os.path.exists(results_dir):
        print(f"Error: {results_dir} directory not found!")
        return

    print("Generating plots...")
    print("-" * 50)

    # Generate strong scaling plot
    print("Creating strong scaling plot...")
    plot_strong_scaling(results_dir)

    # Generate runtime breakdown plot
    print("Creating runtime breakdown plot...")
    plot_runtime_breakdown(results_dir)

    print("-" * 50)
    print("Done! Generated plots:")
    print("  - strong_scaling.png")
    print("  - runtime_breakdown_4gpu.png")


if __name__ == '__main__':
    main()
