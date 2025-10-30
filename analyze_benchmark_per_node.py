"""
Analyze benchmark_app CSV for Per-Node Device Assignment

Usage:
  1. Run benchmark_app with -report_type detailed_counters
  2. Run this script to analyze the CSV

This shows exactly which nodes executed on which device.
"""

import pandas as pd
import sys
from pathlib import Path
from collections import defaultdict
import json

# ============================================================================
# Configuration
# ============================================================================
CSV_FILE = "benchmark_detailed_counters_report.csv"
OUTPUT_JSON = "per_node_device_assignments.json"
OUTPUT_CSV = "per_node_device_assignments.csv"

# ============================================================================
# Check CSV exists
# ============================================================================
print("="*80)
print("Benchmark App Per-Node Device Assignment Analyzer")
print("="*80)
print()

if not Path(CSV_FILE).exists():
    print(f"❌ {CSV_FILE} not found!")
    print()
    print("Generate it by running:")
    print("  benchmark_app -m model.onnx -d HETERO:NPU,CPU -report_type detailed_counters")
    print()
    sys.exit(1)

# ============================================================================
# Load and Parse CSV
# ============================================================================
print(f"Loading {CSV_FILE}...")
try:
    df = pd.read_csv(CSV_FILE)
    print(f"✅ Loaded {len(df)} operations")
except Exception as e:
    print(f"❌ Failed to load CSV: {e}")
    sys.exit(1)

print()
print(f"CSV Columns: {list(df.columns)}")
print()

# ============================================================================
# Device Identification Function
# ============================================================================
def identify_device(exec_type):
    """
    Identify device from execType string

    Common patterns:
    - jit_avx2_f32, jit_gemm, ref_f32, mlas_f32 = CPU
    - npu_* = NPU
    - gpu_*, ocl_*, cuda_* = GPU
    - unknown, None = NOT_RUN (optimized away or fused)
    """
    if pd.isna(exec_type) or exec_type == 'unknown':
        return 'NOT_RUN'

    exec_type_lower = str(exec_type).lower()

    # NPU indicators (check first for priority)
    if 'npu' in exec_type_lower:
        return 'NPU'

    # CPU indicators
    cpu_keywords = ['jit', 'avx', 'sse', 'ref', 'gemm', 'mlas', 'cpu', 'mkldnn']
    if any(kw in exec_type_lower for kw in cpu_keywords):
        return 'CPU'

    # GPU indicators
    gpu_keywords = ['gpu', 'cuda', 'ocl', 'opencl']
    if any(kw in exec_type_lower for kw in gpu_keywords):
        return 'GPU'

    # Unknown
    return 'UNKNOWN'

# Apply device identification
df['device'] = df['execType'].apply(identify_device)

# ============================================================================
# Overall Statistics
# ============================================================================
print("="*80)
print("OVERALL DEVICE EXECUTION STATISTICS")
print("="*80)
print()

print("Operations by Device:")
device_counts = df['device'].value_counts()
for device, count in device_counts.items():
    percentage = (count / len(df)) * 100
    print(f"  {device}: {count} operations ({percentage:.1f}%)")
print()

# Filter to only executed operations
executed_df = df[df['device'].isin(['CPU', 'NPU', 'GPU'])]
print(f"Executed operations: {len(executed_df)} / {len(df)}")
print()

# Time statistics
print("Execution Time by Device:")
for device in ['CPU', 'NPU', 'GPU']:
    device_df = df[df['device'] == device]
    if not device_df.empty and 'realTime' in df.columns:
        total_time = device_df['realTime'].sum()
        avg_time = device_df['realTime'].mean()
        max_time = device_df['realTime'].max()
        count = len(device_df)
        print(f"  {device}:")
        print(f"    Count: {count}")
        print(f"    Total time: {total_time:.3f} ms")
        print(f"    Avg time: {avg_time:.3f} ms")
        print(f"    Max time: {max_time:.3f} ms")
print()

# ============================================================================
# Layer Type Distribution by Device
# ============================================================================
print("="*80)
print("LAYER TYPE DISTRIBUTION BY DEVICE")
print("="*80)
print()

for device in ['CPU', 'NPU', 'GPU']:
    device_df = df[df['device'] == device]
    if device_df.empty:
        continue

    print(f"{device} Layer Types (Top 10):")
    if 'layerType' in df.columns:
        layer_counts = device_df['layerType'].value_counts()
        for layer_type, count in layer_counts.head(10).items():
            percentage = (count / len(device_df)) * 100
            print(f"  {layer_type}: {count} ({percentage:.1f}%)")
    print()

# ============================================================================
# GQA/Attention Operations Analysis
# ============================================================================
print("="*80)
print("GQA/ATTENTION OPERATIONS ANALYSIS")
print("="*80)
print()

# Search for GQA/Attention in layer names
gqa_patterns = ['GQA', 'Attention', 'attention', 'gqa']
gqa_mask = df['layerName'].str.contains('|'.join(gqa_patterns), case=False, na=False)

if gqa_mask.any():
    gqa_df = df[gqa_mask]
    print(f"✅ Found {len(gqa_df)} GQA/Attention operations")
    print()

    # Show device distribution for GQA
    print("GQA Device Assignment:")
    gqa_device_counts = gqa_df['device'].value_counts()
    for device, count in gqa_device_counts.items():
        print(f"  {device}: {count} operations")
    print()

    # Show detailed list
    print("GQA Operations Detail:")
    print("-" * 100)
    for idx, row in gqa_df.iterrows():
        name = str(row['layerName'])[:50]
        layer_type = row['layerType'] if 'layerType' in row else 'N/A'
        device = row['device']
        exec_type = row['execType']
        real_time = row['realTime'] if 'realTime' in row else 0
        print(f"  [{device:3s}] {name:<50s} {layer_type:<20s} {exec_type:<20s} {real_time:>8.3f}ms")
    print()

    # Check if GQA is on CPU (expected behavior)
    gqa_on_cpu = (gqa_df['device'] == 'CPU').sum()
    gqa_on_npu = (gqa_df['device'] == 'NPU').sum()

    if gqa_on_cpu > 0:
        print(f"✅ SUCCESS: {gqa_on_cpu}/{len(gqa_df)} GQA operations executed on CPU")
    if gqa_on_npu > 0:
        print(f"ℹ️  INFO: {gqa_on_npu}/{len(gqa_df)} GQA operations executed on NPU")
    print()

else:
    print("ℹ️  No GQA/Attention operations found in layer names")
    print("   (They might be fused into subgraphs or have different names)")
    print()

# ============================================================================
# Sample Operations by Device
# ============================================================================
print("="*80)
print("SAMPLE OPERATIONS BY DEVICE")
print("="*80)
print()

for device in ['CPU', 'NPU']:
    device_df = df[df['device'] == device]
    if device_df.empty:
        print(f"{device}: No operations")
        print()
        continue

    print(f"{device} Operations (First 15):")
    print("-" * 100)

    for idx, row in device_df.head(15).iterrows():
        name = str(row['layerName'])[:45]
        layer_type = str(row['layerType'])[:15] if 'layerType' in row else 'N/A'
        exec_type = str(row['execType'])[:15]
        real_time = row['realTime'] if 'realTime' in row else 0
        print(f"  {name:<45s} {layer_type:<15s} {exec_type:<15s} {real_time:>8.3f}ms")

    if len(device_df) > 15:
        print(f"  ... and {len(device_df) - 15} more")

    print()

# ============================================================================
# Slowest Operations Analysis
# ============================================================================
if 'realTime' in df.columns:
    print("="*80)
    print("SLOWEST OPERATIONS (Top 20)")
    print("="*80)
    print()

    slowest = df.nlargest(20, 'realTime')
    print(f"{'Layer Name':<50} {'Device':<8} {'Type':<20} {'Time (ms)':<12}")
    print("-" * 100)

    for idx, row in slowest.iterrows():
        name = str(row['layerName'])[:47] + "..." if len(str(row['layerName'])) > 50 else str(row['layerName'])
        device = row['device']
        layer_type = str(row['layerType'])[:17] + "..." if 'layerType' in row and len(str(row['layerType'])) > 20 else str(row.get('layerType', 'N/A'))
        time = row['realTime']
        print(f"{name:<50} {device:<8} {layer_type:<20} {time:<12.3f}")

    print()

# ============================================================================
# Export Results
# ============================================================================
print("="*80)
print("EXPORTING RESULTS")
print("="*80)
print()

# Export to CSV
try:
    export_columns = ['layerName', 'layerType', 'execType', 'device', 'realTime', 'cpuTime']
    # Only include columns that exist
    export_columns = [col for col in export_columns if col in df.columns]

    df[export_columns].to_csv(OUTPUT_CSV, index=False)
    print(f"✅ CSV exported: {OUTPUT_CSV}")
except Exception as e:
    print(f"⚠️  Could not export CSV: {e}")

# Export to JSON
try:
    export_dict = {
        "summary": {
            "total_operations": len(df),
            "executed_operations": len(executed_df),
            "device_counts": device_counts.to_dict(),
            "gqa_found": int(gqa_mask.sum()) if 'gqa_mask' in locals() else 0,
        },
        "operations": []
    }

    for idx, row in df.iterrows():
        op_dict = {
            "name": row['layerName'],
            "type": row['layerType'] if 'layerType' in row else None,
            "device": row['device'],
            "exec_type": row['execType'],
        }
        if 'realTime' in row:
            op_dict["real_time_ms"] = float(row['realTime'])
        export_dict["operations"].append(op_dict)

    with open(OUTPUT_JSON, 'w') as f:
        json.dump(export_dict, f, indent=2)
    print(f"✅ JSON exported: {OUTPUT_JSON}")
except Exception as e:
    print(f"⚠️  Could not export JSON: {e}")

print()

# ============================================================================
# Verification Summary
# ============================================================================
print("="*80)
print("VERIFICATION SUMMARY")
print("="*80)
print()

cpu_ops = len(df[df['device'] == 'CPU'])
npu_ops = len(df[df['device'] == 'NPU'])
total_executed = cpu_ops + npu_ops

print("Device Assignment Verification:")
print(f"  ✅ {cpu_ops} operations executed on CPU ({cpu_ops/total_executed*100:.1f}%)")
print(f"  ✅ {npu_ops} operations executed on NPU ({npu_ops/total_executed*100:.1f}%)")
print()

if 'gqa_mask' in locals() and gqa_mask.any():
    gqa_cpu = (df[gqa_mask]['device'] == 'CPU').sum()
    gqa_npu = (df[gqa_mask]['device'] == 'NPU').sum()
    print("GQA/Attention Operations:")
    if gqa_cpu > 0:
        print(f"  ✅ {gqa_cpu} GQA operations on CPU (manual affinity SUCCESS)")
    if gqa_npu > 0:
        print(f"  ℹ️  {gqa_npu} GQA operations on NPU (automatic assignment)")
    print()

print("Evidence Files Generated:")
print(f"  1. {CSV_FILE} (original benchmark report)")
print(f"  2. {OUTPUT_CSV} (analyzed with device assignments)")
print(f"  3. {OUTPUT_JSON} (JSON format for programmatic use)")
print()

# Check for .dot files
dot_files = list(Path(".").glob("hetero_*.dot"))
if dot_files:
    print("Visualization Files:")
    for dot_file in dot_files:
        print(f"  4. {dot_file.name} (visual device assignment)")
    print()
    print("To view:")
    print(f"  xdot {dot_files[0].name}")
    print()

print("="*80)
print("Per-Node Analysis Complete!")
print("="*80)
print()
print("Next Steps:")
print("  1. Review per_node_device_assignments.csv for details")
print("  2. Check hetero_affinity_*.dot for visual verification")
print("  3. Report findings to JIRA with evidence")
print()
