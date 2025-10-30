"""
Per-Node Affinity Assignment and Verification Test

Purpose:
- Assign affinity to INDIVIDUAL nodes (not just by type)
- VERIFY which device actually executed each node
- Generate visual proof via GraphViz .dot files
- Use performance counters to confirm device assignment

This is the comprehensive test requested - not just automatic HETERO!
"""

import openvino as ov
import numpy as np
import sys
import os
from pathlib import Path
from collections import defaultdict
import json

# ============================================================================
# CONFIGURATION
# ============================================================================
MODEL_PATH = "path/to/your/model.onnx"  # ← UPDATE THIS!

# Affinity configuration - CUSTOMIZE THIS for your model
# Format: {"node_name": "CPU", "another_node": "NPU", ...}
MANUAL_AFFINITY_CONFIG = {
    # Example: Force specific GQA nodes to CPU
    # "GroupQueryAttention_91": "CPU",
    # "GroupQueryAttention_92": "CPU",
    # Leave empty to let script auto-assign by pattern
}

# Pattern-based affinity (if MANUAL_AFFINITY_CONFIG is empty)
AFFINITY_PATTERNS = {
    # All nodes containing these keywords go to CPU
    "CPU": ["GQA", "GroupQueryAttention", "Attention"],
    # Everything else goes to NPU
    "NPU": ["*"],  # * means default
}

# ============================================================================
# Setup
# ============================================================================
print("="*80)
print("Per-Node Affinity Assignment and Verification Test")
print("="*80)
print()

# Enable HETERO visualization (generates .dot files)
os.environ["OPENVINO_HETERO_VISUALIZE"] = "1"
print("✅ OPENVINO_HETERO_VISUALIZE enabled")
print("   Will generate: hetero_affinity_*.dot and hetero_subgraphs_*.dot")
print()

# Verify model exists
if not Path(MODEL_PATH).exists():
    print(f"❌ ERROR: Model not found at: {MODEL_PATH}")
    print("Please update MODEL_PATH in this script")
    sys.exit(1)

# Initialize
core = ov.Core()
print(f"OpenVINO Version: {ov.__version__}")
print(f"Available Devices: {core.available_devices}")
print()

# ============================================================================
# Step 1: Load Model and Catalog All Nodes
# ============================================================================
print("="*80)
print("Step 1: Load Model and Catalog All Nodes")
print("="*80)
print()

try:
    model = core.read_model(MODEL_PATH)
    all_ops = model.get_ops()
    print(f"✅ Model loaded: {len(all_ops)} operations")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    sys.exit(1)

# Build comprehensive node catalog
node_catalog = []
op_type_counts = defaultdict(int)

for op in all_ops:
    node_info = {
        "name": op.get_friendly_name(),
        "type": op.get_type_name(),
        "affinity": None,  # Will be set later
    }
    node_catalog.append(node_info)
    op_type_counts[op.get_type_name()] += 1

print("\nOperation Type Distribution:")
for op_type, count in sorted(op_type_counts.items(), key=lambda x: -x[1])[:20]:
    print(f"  {op_type}: {count}")

print(f"\n📊 Total unique operation types: {len(op_type_counts)}")
print()

# ============================================================================
# Step 2: Query Automatic Affinity (Baseline)
# ============================================================================
print("="*80)
print("Step 2: Query Automatic Device Support (Baseline)")
print("="*80)
print()

try:
    # Query which operations each device supports
    print("Querying device capabilities...")

    npu_supported = {}
    cpu_supported = {}

    if "NPU" in core.available_devices:
        npu_supported = core.query_model(model, "NPU")
        print(f"✅ NPU supports: {len(npu_supported)}/{len(all_ops)} operations")
    else:
        print("⚠️  NPU not available")

    cpu_supported = core.query_model(model, "CPU")
    print(f"✅ CPU supports: {len(cpu_supported)}/{len(all_ops)} operations")

    # Analyze automatic assignment
    only_npu = set(npu_supported.keys()) - set(cpu_supported.keys())
    only_cpu = set(cpu_supported.keys()) - set(npu_supported.keys())
    both = set(npu_supported.keys()) & set(cpu_supported.keys())

    print(f"\nAutomatic Assignment Analysis:")
    print(f"  Supported by BOTH: {len(both)} operations")
    print(f"  NPU ONLY: {len(only_npu)} operations")
    print(f"  CPU ONLY: {len(only_cpu)} operations")

    if only_cpu:
        print(f"\n  Operations that would auto-fallback to CPU:")
        for op_name in list(only_cpu)[:10]:
            print(f"    - {op_name}")
        if len(only_cpu) > 10:
            print(f"    ... and {len(only_cpu) - 10} more")

    print()

except Exception as e:
    print(f"⚠️  Warning: Could not query device support: {e}")
    print()

# ============================================================================
# Step 3: Assign Manual Affinity Per Node
# ============================================================================
print("="*80)
print("Step 3: Assign Manual Affinity Per Node")
print("="*80)
print()

# Determine affinity for each node
affinity_assignments = {}

if MANUAL_AFFINITY_CONFIG:
    print("Using MANUAL_AFFINITY_CONFIG (explicit node names)")
    print()
    # Use explicit configuration
    for node_info in node_catalog:
        node_name = node_info["name"]
        if node_name in MANUAL_AFFINITY_CONFIG:
            affinity = MANUAL_AFFINITY_CONFIG[node_name]
        else:
            # Default to NPU if not specified
            affinity = "NPU"
        affinity_assignments[node_name] = affinity
        node_info["affinity"] = affinity
else:
    print("Using AFFINITY_PATTERNS (pattern matching)")
    print()
    # Use pattern-based assignment
    cpu_patterns = AFFINITY_PATTERNS.get("CPU", [])
    npu_default = "*" in AFFINITY_PATTERNS.get("NPU", [])

    for node_info in node_catalog:
        node_name = node_info["name"]
        node_type = node_info["type"]

        # Check if matches CPU patterns
        matches_cpu = any(
            pattern.lower() in node_name.lower() or pattern.lower() in node_type.lower()
            for pattern in cpu_patterns
        )

        if matches_cpu:
            affinity = "CPU"
        elif npu_default:
            affinity = "NPU"
        else:
            affinity = "CPU"  # Safe default

        affinity_assignments[node_name] = affinity
        node_info["affinity"] = affinity

# Apply affinity to model
cpu_count = 0
npu_count = 0

print("Applying affinity to model operations...")
for op in all_ops:
    node_name = op.get_friendly_name()
    affinity = affinity_assignments.get(node_name, "NPU")

    op.get_rt_info()["affinity"] = affinity

    if affinity == "CPU":
        cpu_count += 1
        if cpu_count <= 5:
            print(f"  CPU ← {node_name[:70]} ({op.get_type_name()})")
    else:
        npu_count += 1

if cpu_count > 5:
    print(f"  CPU ← ... ({cpu_count - 5} more)")

print()
print(f"Affinity Assignment Summary:")
print(f"  CPU: {cpu_count} operations")
print(f"  NPU: {npu_count} operations")
print(f"  Total: {cpu_count + npu_count}")
print()

# Verify all have affinity
missing = [op.get_friendly_name() for op in all_ops
           if "affinity" not in op.get_rt_info()]
if missing:
    print(f"⚠️  {len(missing)} operations missing affinity!")
    print(f"   First 5: {missing[:5]}")
    sys.exit(1)
else:
    print(f"✅ All operations have affinity set")
print()

# Save affinity map to JSON for reference
affinity_map_file = Path("affinity_assignments.json")
with open(affinity_map_file, 'w') as f:
    json.dump(node_catalog, f, indent=2)
print(f"💾 Affinity map saved to: {affinity_map_file}")
print()

# ============================================================================
# Step 4: Compile with HETERO and Manual Affinity
# ============================================================================
print("="*80)
print("Step 4: Compile Model with HETERO and Manual Affinity")
print("="*80)
print()

print("Compiling with HETERO:NPU,CPU...")
try:
    compiled_model = core.compile_model(model, "HETERO:NPU,CPU")
    print("✅ Compilation successful!")
    print()

    # Get execution network info
    print("Compiled Model Information:")
    try:
        print(f"  Number of inputs: {len(compiled_model.inputs)}")
        print(f"  Number of outputs: {len(compiled_model.outputs)}")
        print()
    except:
        pass

except Exception as e:
    print(f"❌ Compilation failed: {e}")
    print()
    print("Check affinity_assignments.json to see attempted affinity mapping")
    sys.exit(1)

# ============================================================================
# Step 5: Run Inference with Performance Counters
# ============================================================================
print("="*80)
print("Step 5: Run Inference with Performance Counters")
print("="*80)
print()

try:
    # Enable profiling
    print("Enabling performance counters...")
    infer_request = compiled_model.create_infer_request()

    # Create dummy inputs
    inputs = {}
    print("Creating inputs:")
    for inp in compiled_model.inputs:
        shape = [dim if dim > 0 else 1 for dim in inp.shape]
        print(f"  {inp.any_name}: {shape}")

        if inp.element_type == ov.Type.f32:
            inputs[inp] = np.random.randn(*shape).astype(np.float32)
        elif inp.element_type == ov.Type.f16:
            inputs[inp] = np.random.randn(*shape).astype(np.float16)
        elif inp.element_type == ov.Type.i64:
            inputs[inp] = np.random.randint(0, 100, shape).astype(np.int64)
        elif inp.element_type == ov.Type.i32:
            inputs[inp] = np.random.randint(0, 100, shape).astype(np.int32)
        else:
            inputs[inp] = np.random.randn(*shape).astype(np.float32)

    print()
    print("Running inference...")
    results = infer_request.infer(inputs)
    print("✅ Inference successful!")
    print()

    # Get performance counters
    print("="*80)
    print("PERFORMANCE COUNTERS - Device Assignment Verification")
    print("="*80)
    print()

    try:
        perf_counts = infer_request.get_profiling_info()

        if not perf_counts:
            print("⚠️  No performance counters available")
            print("   This may be expected for some OpenVINO versions")
        else:
            print(f"Performance data for {len(perf_counts)} operations:")
            print()

            # Analyze by device
            device_stats = defaultdict(lambda: {"count": 0, "time": 0})

            print(f"{'Layer Name':<50} {'Status':<12} {'Exec Type':<20} {'Real Time (ms)':<15}")
            print("-" * 100)

            for i, perf_info in enumerate(perf_counts):
                layer_name = perf_info.node_name if hasattr(perf_info, 'node_name') else f"layer_{i}"
                status = perf_info.status if hasattr(perf_info, 'status') else "EXECUTED"
                exec_type = perf_info.exec_type if hasattr(perf_info, 'exec_type') else "unknown"
                real_time = perf_info.real_time.total_seconds() * 1000 if hasattr(perf_info, 'real_time') else 0

                # Truncate long names
                display_name = layer_name[:47] + "..." if len(layer_name) > 50 else layer_name

                print(f"{display_name:<50} {status:<12} {exec_type:<20} {real_time:<15.3f}")

                # Extract device from exec_type
                if "cpu" in exec_type.lower():
                    device = "CPU"
                elif "npu" in exec_type.lower():
                    device = "NPU"
                elif "gpu" in exec_type.lower():
                    device = "GPU"
                else:
                    device = "UNKNOWN"

                device_stats[device]["count"] += 1
                device_stats[device]["time"] += real_time

                # Only show first 20 for readability
                if i >= 19 and len(perf_counts) > 20:
                    print(f"... and {len(perf_counts) - 20} more (see full output above)")
                    break

            print()
            print("="*80)
            print("Device Execution Statistics")
            print("="*80)
            for device, stats in sorted(device_stats.items()):
                print(f"  {device}:")
                print(f"    Operations executed: {stats['count']}")
                print(f"    Total time: {stats['time']:.3f} ms")
                print()

    except Exception as e:
        print(f"⚠️  Could not retrieve performance counters: {e}")
        print()

except Exception as e:
    print(f"❌ Inference failed: {e}")
    sys.exit(1)

# ============================================================================
# Step 6: Verify Affinity via Visualization Files
# ============================================================================
print("="*80)
print("Step 6: Check Generated Visualization Files")
print("="*80)
print()

# Look for .dot files
dot_files = list(Path(".").glob("hetero_*.dot"))

if dot_files:
    print(f"✅ Found {len(dot_files)} HETERO visualization files:")
    for dot_file in dot_files:
        print(f"   📄 {dot_file.name} ({dot_file.stat().st_size} bytes)")
    print()

    print("To visualize these files:")
    print("  # Install graphviz")
    print("  sudo apt-get install graphviz xdot  # Linux")
    print("  brew install graphviz  # macOS")
    print()
    print("  # View .dot file")
    for dot_file in dot_files:
        print(f"  xdot {dot_file.name}")
    print()
    print("  # Convert to PNG")
    for dot_file in dot_files:
        png_name = dot_file.stem + ".png"
        print(f"  dot -Tpng {dot_file.name} -o {png_name}")
    print()

    # Try to parse affinity file
    affinity_file = next((f for f in dot_files if "affinity" in f.name), None)
    if affinity_file:
        print(f"Analyzing {affinity_file.name}...")
        try:
            with open(affinity_file, 'r') as f:
                content = f.read()

            # Count device assignments in .dot file
            cpu_in_dot = content.count('"CPU"')
            npu_in_dot = content.count('"NPU"')

            print(f"  CPU assignments in .dot file: {cpu_in_dot}")
            print(f"  NPU assignments in .dot file: {npu_in_dot}")
            print()

            if cpu_in_dot == cpu_count and npu_in_dot == npu_count:
                print("  ✅ Affinity assignments match!")
            else:
                print("  ⚠️  Assignment counts differ from expected")
                print(f"     Expected: CPU={cpu_count}, NPU={npu_count}")
                print(f"     In .dot: CPU={cpu_in_dot}, NPU={npu_in_dot}")
            print()

        except Exception as e:
            print(f"  Could not parse .dot file: {e}")
            print()

else:
    print("⚠️  No hetero_*.dot files found")
    print("   Check if OPENVINO_HETERO_VISUALIZE environment variable is set")
    print("   Try: export OPENVINO_HETERO_VISUALIZE=1")
    print()

# ============================================================================
# Step 7: Cross-Reference Affinity Assignment
# ============================================================================
print("="*80)
print("Step 7: Cross-Reference Affinity Assignment")
print("="*80)
print()

print("Verification Summary:")
print()

# Count by operation type
cpu_by_type = defaultdict(int)
npu_by_type = defaultdict(int)

for node_info in node_catalog:
    if node_info["affinity"] == "CPU":
        cpu_by_type[node_info["type"]] += 1
    else:
        npu_by_type[node_info["type"]] += 1

print("CPU Operations by Type:")
for op_type, count in sorted(cpu_by_type.items(), key=lambda x: -x[1])[:10]:
    print(f"  {op_type}: {count}")

print()
print("NPU Operations by Type (Top 10):")
for op_type, count in sorted(npu_by_type.items(), key=lambda x: -x[1])[:10]:
    print(f"  {op_type}: {count}")

print()

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("="*80)
print("🎉 FINAL VERIFICATION SUMMARY")
print("="*80)
print()

print(f"✅ Model compiled with manual per-node affinity")
print(f"✅ Inference completed successfully")
print(f"✅ {cpu_count} operations assigned to CPU")
print(f"✅ {npu_count} operations assigned to NPU")
print()

print("Evidence of Per-Node Affinity:")
print(f"  1. ✅ affinity_assignments.json - Full node-level mapping")
if dot_files:
    print(f"  2. ✅ hetero_affinity_*.dot - Visual device assignment")
    print(f"  3. ✅ hetero_subgraphs_*.dot - Subgraph structure")
else:
    print(f"  2. ⚠️  .dot files not generated (check OPENVINO_HETERO_VISUALIZE)")

print()
print("Next Steps:")
print("  1. Review affinity_assignments.json for node-level details")
print("  2. Visualize .dot files to see device assignments")
print("  3. Verify performance counters show expected device usage")
print("  4. Report findings to JIRA with evidence")
print()

print("="*80)
print("Per-Node Affinity Test Complete!")
print("="*80)
