# Benchmark App: Per-Node Affinity Verification Guide

**Purpose**: Verify HETERO device assignment per individual node using benchmark_app

**Key**: Use `-report_type detailed_counters` to get CSV with full node names and device info

---

## Quick Start - Per-Node Verification

### Step 1: Enable Visualization
```bash
# This generates .dot files showing device assignments
export OPENVINO_HETERO_VISUALIZE=1
```

### Step 2: Run with Detailed Counters
```bash
benchmark_app \
  -m your_model.onnx \
  -d HETERO:NPU,CPU \
  -report_type detailed_counters \
  -pc
```

**This generates**:
- `benchmark_detailed_counters_report.csv` - Full node names with execution info
- `hetero_affinity_<model>.dot` - Visual device assignment
- `hetero_subgraphs_<model>.dot` - Subgraph structure

### Step 3: Analyze Results
```python
import pandas as pd

# Load CSV with full node details
df = pd.read_csv('benchmark_detailed_counters_report.csv')

# Show all columns
print(df.columns)
# Expected: ['layerName', 'execStatus', 'layerType', 'execType', 'realTime', 'cpuTime']

# Find GQA operations
gqa_ops = df[df['layerName'].str.contains('GQA|Attention', case=False, na=False)]
print("\nGQA Operations:")
print(gqa_ops[['layerName', 'execType', 'realTime']])

# Identify device from execType
# Examples:
#   jit_avx2_f32 = CPU
#   jit_gemm_f32 = CPU
#   npu_* = NPU
#   unknown = Not executed or fused

def identify_device(exec_type):
    if 'npu' in exec_type.lower():
        return 'NPU'
    elif 'cpu' in exec_type.lower() or 'jit' in exec_type.lower() or 'avx' in exec_type.lower():
        return 'CPU'
    elif 'gpu' in exec_type.lower():
        return 'GPU'
    else:
        return 'UNKNOWN'

df['device'] = df['execType'].apply(identify_device)

# Count by device
print("\nOperations by Device:")
print(df['device'].value_counts())

# Show which specific nodes ran on which device
print("\nCPU Operations:")
print(df[df['device'] == 'CPU'][['layerName', 'layerType', 'realTime']].head(10))

print("\nNPU Operations:")
print(df[df['device'] == 'NPU'][['layerName', 'layerType', 'realTime']].head(10))
```

---

## Manual Affinity Assignment with Python + benchmark_app

Since benchmark_app doesn't support manual affinity directly, use this workflow:

### Step 1: Create Pre-Configured Model (Python)
```python
import openvino as ov
import os

# Enable visualization
os.environ["OPENVINO_HETERO_VISUALIZE"] = "1"

# Load model
core = ov.Core()
model = core.read_model("your_model.onnx")

# Assign affinity per node
for op in model.get_ops():
    node_name = op.get_friendly_name()
    node_type = op.get_type_name()

    # Example: All GQA to CPU
    if 'GQA' in node_type or 'Attention' in node_type:
        op.get_rt_info()["affinity"] = "CPU"
        print(f"CPU ← {node_name}")
    else:
        op.get_rt_info()["affinity"] = "NPU"

# Save as OpenVINO IR
ov.serialize(model, "model_with_affinity.xml", "model_with_affinity.bin")
print("✅ Saved model with manual affinity")
```

### Step 2: Run benchmark_app with Pre-Configured Model
```bash
benchmark_app \
  -m model_with_affinity.xml \
  -d HETERO:NPU,CPU \
  -report_type detailed_counters \
  -pc
```

### Step 3: Verify Affinity Was Applied
```bash
# Check .dot files
ls -lh hetero_*.dot

# View assignments
xdot hetero_affinity_*.dot

# Or convert to PNG
dot -Tpng hetero_affinity_model_with_affinity.dot -o affinity_proof.png
```

---

## Python Script: Complete Per-Node Analysis

```python
"""
analyze_benchmark_per_node.py - Analyze benchmark_app CSV for per-node device assignment
"""

import pandas as pd
import sys
from pathlib import Path
from collections import defaultdict

CSV_FILE = "benchmark_detailed_counters_report.csv"

if not Path(CSV_FILE).exists():
    print(f"❌ {CSV_FILE} not found!")
    print("Run benchmark_app with -report_type detailed_counters first")
    sys.exit(1)

# Load CSV
df = pd.read_csv(CSV_FILE)

print("="*80)
print("Per-Node Device Assignment Analysis")
print("="*80)
print()

# Show structure
print(f"Total operations: {len(df)}")
print(f"Columns: {list(df.columns)}")
print()

# Identify device from execType
def identify_device(exec_type):
    if pd.isna(exec_type) or exec_type == 'unknown':
        return 'NOT_RUN'
    elif 'npu' in str(exec_type).lower():
        return 'NPU'
    elif any(keyword in str(exec_type).lower() for keyword in ['cpu', 'jit', 'avx', 'sse', 'ref', 'gemm', 'mlas']):
        return 'CPU'
    elif 'gpu' in str(exec_type).lower():
        return 'GPU'
    else:
        return 'UNKNOWN'

df['device'] = df['execType'].apply(identify_device)

# Device statistics
print("Device Execution Statistics:")
print(df['device'].value_counts())
print()

# Time by device
print("Time by Device:")
for device in ['CPU', 'NPU', 'GPU']:
    if device in df['device'].values:
        device_df = df[df['device'] == device]
        total_time = device_df['realTime'].sum()
        count = len(device_df)
        print(f"  {device}: {count} operations, {total_time:.3f} ms total")
print()

# Layer type distribution by device
print("="*80)
print("Layer Types by Device")
print("="*80)
print()

for device in ['CPU', 'NPU']:
    if device not in df['device'].values:
        continue

    device_df = df[df['device'] == device]
    print(f"{device} Layer Types:")
    layer_counts = device_df['layerType'].value_counts()
    for layer_type, count in layer_counts.head(10).items():
        print(f"  {layer_type}: {count}")
    print()

# Find specific operations (e.g., GQA)
print("="*80)
print("GQA/Attention Operations")
print("="*80)
print()

gqa_mask = df['layerName'].str.contains('GQA|Attention', case=False, na=False)
if gqa_mask.any():
    gqa_df = df[gqa_mask]
    print(f"Found {len(gqa_df)} GQA/Attention operations:")
    print()
    print(gqa_df[['layerName', 'layerType', 'device', 'execType', 'realTime']].to_string())
    print()

    # Check which device executed GQA
    gqa_devices = gqa_df['device'].value_counts()
    print("GQA Device Assignment:")
    for device, count in gqa_devices.items():
        print(f"  {device}: {count} operations")
    print()
else:
    print("No GQA/Attention operations found in layer names")
    print()

# Show specific nodes on CPU (first 20)
print("="*80)
print("Sample CPU Operations (First 20)")
print("="*80)
cpu_ops = df[df['device'] == 'CPU'].head(20)
print(cpu_ops[['layerName', 'layerType', 'execType', 'realTime']].to_string())
print()

# Show specific nodes on NPU (first 20)
print("="*80)
print("Sample NPU Operations (First 20)")
print("="*80)
npu_ops = df[df['device'] == 'NPU'].head(20)
if not npu_ops.empty:
    print(npu_ops[['layerName', 'layerType', 'execType', 'realTime']].to_string())
else:
    print("No NPU operations detected")
print()

# Export device assignments
output_file = "per_node_device_assignments.csv"
df[['layerName', 'layerType', 'execType', 'device', 'realTime']].to_csv(output_file, index=False)
print(f"💾 Per-node assignments saved to: {output_file}")
print()

print("="*80)
print("Analysis Complete")
print("="*80)
```

**Run it:**
```bash
python analyze_benchmark_per_node.py
```

---

## Visualization Workflow

### View .dot Files Interactively
```bash
# Install graphviz
sudo apt-get install graphviz xdot  # Linux
brew install graphviz  # macOS

# View interactively
xdot hetero_affinity_*.dot
```

### Convert to PNG
```bash
# Affinity visualization
dot -Tpng hetero_affinity_model.dot -o affinity.png

# Subgraph structure
dot -Tpng hetero_subgraphs_model.dot -o subgraphs.png

# View
open affinity.png  # macOS
xdg-open affinity.png  # Linux
```

### What to Look for in .dot Files

In `hetero_affinity_*.dot`:
- Each node shows: `[device="CPU"]` or `[device="NPU"]`
- Color coding: Different devices = different colors
- Edges show data flow between nodes

In `hetero_subgraphs_*.dot`:
- Shows how model is split into subgraphs
- Each subgraph = one device
- Data transfers between subgraphs = host memory copies

---

## Troubleshooting

### Issue: CSV Only Shows "subgraph0: v_ca..."
**Problem**: Layer names are truncated in console output

**Solution**: Use `-report_type detailed_counters` (not just `-pc`)
```bash
# Wrong - truncated names
benchmark_app -m model.onnx -d HETERO:NPU,CPU -pc

# Right - full names in CSV
benchmark_app -m model.onnx -d HETERO:NPU,CPU -report_type detailed_counters
```

### Issue: No .dot Files Generated
**Problem**: OPENVINO_HETERO_VISUALIZE not set

**Solution**:
```bash
export OPENVINO_HETERO_VISUALIZE=1
benchmark_app -m model.onnx -d HETERO:NPU,CPU -report_type detailed_counters
```

### Issue: All Operations Show execType="unknown"
**Problem**: Operations were fused or not executed

**Causes**:
1. Graph optimization fused operations
2. Operations were optimized away
3. Operations are subgraphs (internal ops not shown)

**Check**: Look at `layerType` instead of `execType`

### Issue: Cannot Identify Which Device Executed Node
**Problem**: execType doesn't clearly indicate device

**Solution**: Use mapping heuristics:
```python
def identify_device(exec_type):
    exec_type_lower = str(exec_type).lower()

    # CPU indicators
    if any(kw in exec_type_lower for kw in
           ['jit', 'avx', 'sse', 'ref', 'gemm', 'mlas', 'cpu']):
        return 'CPU'

    # NPU indicators
    if 'npu' in exec_type_lower:
        return 'NPU'

    # GPU indicators
    if any(kw in exec_type_lower for kw in ['gpu', 'cuda', 'ocl']):
        return 'GPU'

    # Unknown
    return 'UNKNOWN'
```

---

## Manual Affinity Test Workflow

### Complete Step-by-Step

**1. Prepare Model with Manual Affinity**
```python
# set_manual_affinity.py
import openvino as ov
import os

os.environ["OPENVINO_HETERO_VISUALIZE"] = "1"

core = ov.Core()
model = core.read_model("psu0_model.onnx")

# Manual assignment
cpu_count = 0
npu_count = 0

for op in model.get_ops():
    name = op.get_friendly_name()
    type_name = op.get_type_name()

    # Your custom logic here
    if 'GQA' in type_name or 'Attention' in type_name:
        op.get_rt_info()["affinity"] = "CPU"
        cpu_count += 1
        print(f"CPU ← {name}")
    else:
        op.get_rt_info()["affinity"] = "NPU"
        npu_count += 1

print(f"\nAssigned: {cpu_count} to CPU, {npu_count} to NPU")

# Save with affinity
ov.serialize(model, "psu0_with_affinity.xml", "psu0_with_affinity.bin")
print("✅ Saved model with manual affinity")
```

**2. Run Benchmark App**
```bash
python set_manual_affinity.py

benchmark_app \
  -m psu0_with_affinity.xml \
  -d HETERO:NPU,CPU \
  -report_type detailed_counters \
  -pc
```

**3. Verify Affinity Applied**
```python
# verify_affinity.py
import pandas as pd

df = pd.read_csv('benchmark_detailed_counters_report.csv')

# Identify devices
def get_device(exec_type):
    if 'npu' in str(exec_type).lower():
        return 'NPU'
    elif 'jit' in str(exec_type).lower() or 'avx' in str(exec_type).lower():
        return 'CPU'
    return 'UNKNOWN'

df['device'] = df['execType'].apply(get_device)

# Count
print("Execution Summary:")
print(df['device'].value_counts())

# Check GQA specifically
gqa = df[df['layerName'].str.contains('GQA|Attention', case=False, na=False)]
if not gqa.empty:
    print("\nGQA Operations:")
    print(gqa[['layerName', 'device', 'execType']])

    gqa_on_cpu = (gqa['device'] == 'CPU').sum()
    print(f"\n✅ {gqa_on_cpu}/{len(gqa)} GQA ops executed on CPU")
```

**4. Visual Verification**
```bash
# View .dot file
xdot hetero_affinity_psu0_with_affinity.dot

# Look for:
# - Nodes with [device="CPU"] label
# - GQA operations colored differently than others
# - Subgraph boundaries (where data transfers occur)
```

---

## Summary: Full Per-Node Verification Checklist

✅ **Evidence 1: CSV Report**
- [ ] Generated `benchmark_detailed_counters_report.csv`
- [ ] Contains full node names (not truncated)
- [ ] Shows execType indicating device
- [ ] Can identify which nodes ran on CPU vs NPU

✅ **Evidence 2: Visualization**
- [ ] Generated `hetero_affinity_*.dot` file
- [ ] Shows device assignment per node
- [ ] Can visually confirm CPU/NPU assignments
- [ ] Converted to PNG for documentation

✅ **Evidence 3: Performance Analysis**
- [ ] CPU time vs NPU time measured
- [ ] Specific operations (e.g., GQA) confirmed on target device
- [ ] No unexpected fallbacks
- [ ] Performance meets expectations

✅ **Evidence 4: Manual Affinity Proof**
- [ ] Pre-configured model with `rt_info["affinity"]`
- [ ] Compiled successfully with HETERO
- [ ] Inference completed without errors
- [ ] Affinity assignments match expectations

---

**Use these techniques to prove per-node affinity works!**

Report all evidence (CSV, .dot files, analysis) to JIRA to demonstrate feasibility.
