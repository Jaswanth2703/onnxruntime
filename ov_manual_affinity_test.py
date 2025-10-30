"""
OVEP HETERO Affinity POC - Part 2: Test Manual Affinity with OpenVINO Direct

This script bypasses ONNX Runtime and uses OpenVINO Python API directly to:
1. Load the ONNX model
2. Query automatic device affinity assignments
3. Manually set affinity (GQA → CPU, others → NPU)
4. Analyze ONNX → OV node name mapping complexity

Purpose:
    - Understand how manual affinity works in OpenVINO
    - Analyze node name mapping challenges
    - Determine what OVEP needs to expose to users

Requirements:
    pip install openvino openvino-dev onnx

Author: Jaswanth Gannamaneni
Date: October 2025
JIRA: [POC] Support for HETERO affinity in OVEP
"""

import openvino as ov
import onnx
import numpy as np
import sys
from pathlib import Path
from collections import defaultdict

# ============================================================================
# CONFIGURATION - CHANGE THIS TO YOUR MODEL PATH
# ============================================================================
MODEL_PATH = "path/to/your/psu0_model.onnx"  # ← CHANGE THIS!

# ============================================================================
# Setup
# ============================================================================
print("=" * 80)
print("OVEP HETERO Affinity POC - Part 2: Manual Affinity with OpenVINO Direct")
print("=" * 80)
print()

# Verify model exists
if not Path(MODEL_PATH).exists():
    print(f"❌ ERROR: Model not found at: {MODEL_PATH}")
    print()
    print("Please update MODEL_PATH in this script to point to your PSU0 model")
    print("Example: MODEL_PATH = 'C:/models/psu0_model.onnx'")
    sys.exit(1)

print(f"✅ Model found: {MODEL_PATH}")
print()

# Initialize OpenVINO Core
core = ov.Core()
print(f"OpenVINO Version: {ov.__version__}")
print()

# Check available devices
available_devices = core.available_devices
print(f"Available Devices: {available_devices}")
print()

# ============================================================================
# Step 1: Load ONNX Model
# ============================================================================
print("=" * 80)
print("STEP 1: Load ONNX Model")
print("=" * 80)
print()

try:
    # Load ONNX model metadata
    onnx_model = onnx.load(MODEL_PATH)
    print(f"✅ ONNX model loaded")
    print(f"   IR Version: {onnx_model.ir_version}")
    print(f"   Producer: {onnx_model.producer_name} {onnx_model.producer_version}")
    print(f"   Opset: {onnx_model.opset_import[0].version if onnx_model.opset_import else 'unknown'}")
    print()

    # Count ONNX nodes
    onnx_nodes = list(onnx_model.graph.node)
    print(f"ONNX Graph Statistics:")
    print(f"   Total nodes: {len(onnx_nodes)}")
    print(f"   Inputs: {len(onnx_model.graph.input)}")
    print(f"   Outputs: {len(onnx_model.graph.output)}")
    print()

    # Count operation types in ONNX
    onnx_op_types = defaultdict(int)
    for node in onnx_nodes:
        onnx_op_types[node.op_type] += 1

    print(f"ONNX Operation Types (Top 10):")
    for op_type, count in sorted(onnx_op_types.items(), key=lambda x: -x[1])[:10]:
        print(f"   {op_type}: {count}")
    print()

    # Look for GQA operations specifically
    gqa_nodes = [node for node in onnx_nodes
                 if 'GQA' in node.op_type or 'GroupQueryAttention' in node.op_type
                 or 'Attention' in node.op_type]
    print(f"GQA/Attention Operations Found: {len(gqa_nodes)}")
    if gqa_nodes:
        print("   GQA/Attention node names:")
        for node in gqa_nodes:
            print(f"      - {node.name} (op: {node.op_type})")
    print()

except Exception as e:
    print(f"❌ Error loading ONNX model: {e}")
    sys.exit(1)

# ============================================================================
# Step 2: Convert ONNX to OpenVINO IR
# ============================================================================
print("=" * 80)
print("STEP 2: Convert ONNX to OpenVINO IR")
print("=" * 80)
print()

try:
    # Read model using OpenVINO
    print("Converting ONNX model to OpenVINO IR...")
    ov_model = core.read_model(model=MODEL_PATH)
    print(f"✅ OpenVINO model created")
    print()

    # Get OV operations
    ov_ops = ov_model.get_ops()
    print(f"OpenVINO IR Statistics:")
    print(f"   Total operations: {len(ov_ops)}")
    print()

    # Count operation types in OV
    ov_op_types = defaultdict(int)
    for op in ov_ops:
        ov_op_types[op.get_type_name()] += 1

    print(f"OpenVINO Operation Types (Top 10):")
    for op_type, count in sorted(ov_op_types.items(), key=lambda x: -x[1])[:10]:
        print(f"   {op_type}: {count}")
    print()

except Exception as e:
    print(f"❌ Error converting to OpenVINO IR: {e}")
    sys.exit(1)

# ============================================================================
# Step 3: Query Automatic Affinity (HETERO Query Model)
# ============================================================================
print("=" * 80)
print("STEP 3: Query Automatic Device Affinity")
print("=" * 80)
print()

try:
    # Use query_model to see what OpenVINO would automatically assign
    print("Querying device support for HETERO:NPU,CPU...")

    # Query NPU support
    try:
        npu_supported = core.query_model(ov_model, "NPU")
        print(f"✅ NPU Query Complete: {len(npu_supported)} operations supported")
    except Exception as e:
        print(f"⚠️  NPU Query Failed: {e}")
        npu_supported = {}

    # Query CPU support
    try:
        cpu_supported = core.query_model(ov_model, "CPU")
        print(f"✅ CPU Query Complete: {len(cpu_supported)} operations supported")
    except Exception as e:
        print(f"⚠️  CPU Query Failed: {e}")
        cpu_supported = {}

    print()

    # Analyze which operations would go where
    print("Automatic Assignment Analysis:")
    npu_only = set(npu_supported.keys()) - set(cpu_supported.keys())
    cpu_only = set(cpu_supported.keys()) - set(npu_supported.keys())
    both = set(npu_supported.keys()) & set(cpu_supported.keys())

    print(f"   Supported by BOTH devices: {len(both)} operations")
    print(f"   Supported by NPU ONLY: {len(npu_only)} operations")
    print(f"   Supported by CPU ONLY: {len(cpu_only)} operations")
    print()

    # Check GQA specifically
    if gqa_nodes:
        print("GQA Operation Support:")
        for node in gqa_nodes[:5]:  # Show first 5 GQA nodes
            # Try to find corresponding OV node
            # Note: This mapping is not straightforward!
            found_in_npu = any(node.name in npu_key for npu_key in npu_supported.keys())
            found_in_cpu = any(node.name in cpu_key for cpu_key in cpu_supported.keys())
            print(f"   ONNX: {node.name}")
            print(f"      NPU Support: {found_in_npu}")
            print(f"      CPU Support: {found_in_cpu}")
    print()

except Exception as e:
    print(f"⚠️  Warning: Could not query device support: {e}")
    print()

# ============================================================================
# Step 4: Analyze ONNX → OV Node Name Mapping
# ============================================================================
print("=" * 80)
print("STEP 4: ONNX → OpenVINO Node Name Mapping Analysis")
print("=" * 80)
print()

print("Analyzing node name mapping complexity...")
print()

# Get ONNX node names
onnx_node_names = {node.name for node in onnx_nodes if node.name}
print(f"ONNX Nodes with names: {len(onnx_node_names)}")

# Get OV node names
ov_node_names = {op.get_friendly_name() for op in ov_ops}
print(f"OpenVINO Node names: {len(ov_node_names)}")
print()

# Try to find mapping
print("Name Mapping Analysis:")
exact_matches = 0
partial_matches = 0
no_matches = 0

mapping_examples = []
for onnx_name in list(onnx_node_names)[:10]:  # Sample first 10
    # Look for exact match
    if onnx_name in ov_node_names:
        exact_matches += 1
        mapping_examples.append((onnx_name, onnx_name, "EXACT"))
    else:
        # Look for partial match
        found = False
        for ov_name in ov_node_names:
            if onnx_name in ov_name or ov_name in onnx_name:
                partial_matches += 1
                mapping_examples.append((onnx_name, ov_name, "PARTIAL"))
                found = True
                break
        if not found:
            no_matches += 1
            mapping_examples.append((onnx_name, "NOT FOUND", "NO MATCH"))

print(f"   Exact matches: {exact_matches}/10")
print(f"   Partial matches: {partial_matches}/10")
print(f"   No matches: {no_matches}/10")
print()

print("Sample Mapping (first 10 nodes):")
for onnx_name, ov_name, match_type in mapping_examples:
    print(f"   {match_type:10s} | ONNX: {onnx_name[:40]:40s} → OV: {ov_name[:40]}")
print()

# Mapping complexity assessment
if exact_matches >= 7:
    complexity = "LOW"
    complexity_desc = "Most names match exactly - easy to implement name-based API"
elif partial_matches + exact_matches >= 7:
    complexity = "MEDIUM"
    complexity_desc = "Some transformation needed - feasible with pattern matching"
else:
    complexity = "HIGH"
    complexity_desc = "Significant name changes - type-based API recommended"

print(f"🎯 Mapping Complexity: {complexity}")
print(f"   {complexity_desc}")
print()

# ============================================================================
# Step 5: Manual Affinity Assignment
# ============================================================================
print("=" * 80)
print("STEP 5: Set Manual Affinity (GQA → CPU, Others → NPU)")
print("=" * 80)
print()

try:
    print("Setting manual affinity on each operation...")

    gqa_op_count = 0
    npu_op_count = 0
    other_op_count = 0

    for op in ov_ops:
        op_type = op.get_type_name()
        op_name = op.get_friendly_name()

        # Check if this is a GQA or Attention operation
        is_gqa = any(keyword in op_type for keyword in ['Attention', 'GQA', 'GroupQueryAttention'])

        if is_gqa:
            # Assign GQA operations to CPU
            op.get_rt_info()["affinity"] = "CPU"
            gqa_op_count += 1
            if gqa_op_count <= 3:  # Show first 3
                print(f"   CPU ← {op_name} ({op_type})")
        else:
            # Assign all other operations to NPU
            op.get_rt_info()["affinity"] = "NPU"
            npu_op_count += 1

    print()
    print(f"✅ Manual affinity set:")
    print(f"   GQA/Attention → CPU: {gqa_op_count} operations")
    print(f"   Others → NPU: {npu_op_count} operations")
    print(f"   Total: {gqa_op_count + npu_op_count} operations")
    print()

    # CRITICAL: OpenVINO requires affinity for ALL operations
    ops_without_affinity = []
    for op in ov_ops:
        if "affinity" not in op.get_rt_info():
            ops_without_affinity.append(op.get_friendly_name())

    if ops_without_affinity:
        print(f"⚠️  WARNING: {len(ops_without_affinity)} operations missing affinity!")
        print("   OpenVINO requires affinity for ALL ops when using manual mode")
        print(f"   First few: {ops_without_affinity[:5]}")
        print()
    else:
        print(f"✅ All operations have affinity set")
        print()

except Exception as e:
    print(f"❌ Error setting manual affinity: {e}")
    sys.exit(1)

# ============================================================================
# Step 6: Compile Model with Manual Affinity
# ============================================================================
print("=" * 80)
print("STEP 6: Compile Model with Manual Affinity")
print("=" * 80)
print()

try:
    print("Compiling model with HETERO:NPU,CPU and manual affinity...")

    # Compile with HETERO device
    compiled_model = core.compile_model(ov_model, "HETERO:NPU,CPU")

    print(f"✅ SUCCESS: Model compiled with manual affinity!")
    print()

    # Get compilation info
    print("Compiled Model Info:")
    print(f"   Device: {compiled_model.get_property('PERFORMANCE_HINT')}")
    print(f"   Inputs: {[inp.any_name for inp in compiled_model.inputs]}")
    print(f"   Outputs: {[out.any_name for out in compiled_model.outputs]}")
    print()

    # Try to run inference
    print("Testing inference with compiled model...")

    # Create dummy inputs
    inputs = {}
    for input_info in compiled_model.inputs:
        shape = input_info.shape
        # Handle dynamic dimensions
        concrete_shape = [dim if dim > 0 else 1 for dim in shape]
        inputs[input_info.any_name] = np.random.randn(*concrete_shape).astype(np.float32)

    # Run inference
    infer_request = compiled_model.create_infer_request()
    results = infer_request.infer(inputs)

    print(f"✅ SUCCESS: Inference completed with manual affinity!")
    print(f"   Output count: {len(results)}")
    print()

except Exception as e:
    error_msg = str(e)
    print(f"❌ FAILED: Model compilation or inference failed")
    print(f"   Error: {error_msg}")
    print()

    # Analyze error
    if "CPU" in error_msg and ("GQA" in error_msg or "Attention" in error_msg):
        print("💡 Analysis: GQA operations not supported on CPU")
        print("   This confirms Scenario B from Part 1")
        print("   Blocker: Need OpenVINO team to add GQA CPU support")
    elif "NPU" in error_msg:
        print("💡 Analysis: NPU device issue")
        print("   Check NPU driver installation and device availability")
    else:
        print("💡 Analysis: Unexpected error - needs investigation")

    print()

# ============================================================================
# Summary for JIRA
# ============================================================================
print("=" * 80)
print("SUMMARY FOR JIRA TICKET")
print("=" * 80)
print()

print(f"""
## Part 2 Results: OpenVINO Manual Affinity Test

**Model Analysis:**
- ONNX Nodes: {len(onnx_nodes)}
- OpenVINO Operations: {len(ov_ops)}
- GQA/Attention Operations: {len(gqa_nodes)}

**Node Name Mapping:**
- Complexity: {complexity}
- Exact Matches: {exact_matches}/10 sample
- Partial Matches: {partial_matches}/10 sample
- Assessment: {complexity_desc}

**Manual Affinity Test:**
- GQA operations assigned to CPU: {gqa_op_count if 'gqa_op_count' in locals() else 'N/A'}
- Other operations assigned to NPU: {npu_op_count if 'npu_op_count' in locals() else 'N/A'}
- Compilation: {'SUCCESS ✅' if 'compiled_model' in locals() else 'FAILED ❌'}
- Inference: {'SUCCESS ✅' if 'results' in locals() else 'FAILED ❌'}

**Key Findings:**
1. OpenVINO manual affinity API works via rt_info["affinity"]
2. ALL operations must have affinity set (no partial assignment)
3. ONNX→OV node name mapping is {complexity} complexity
4. {('GQA CPU support is ' + ('AVAILABLE ✅' if 'results' in locals() else 'MISSING ⚠️'))}

**Design Recommendation:**
{
  f"Option 2: Type-based API - Covers most use cases with {complexity} name mapping"
  if complexity in ["MEDIUM", "HIGH"]
  else "Option 4: Hybrid API - Name mapping is feasible, can support both"
}

**Implementation Notes for OVEP:**
1. Need to track ONNX node names during model conversion
2. Affinity must be set AFTER CreateOVModel() but BEFORE CompileModel()
3. Location: basic_backend.cc line 113-115
4. Must set affinity for ALL operations (iterate through ov_model.get_ops())

**Test Environment:**
- OpenVINO Version: {ov.__version__}
- Available Devices: {available_devices}
- Model: {Path(MODEL_PATH).name}
- Date: October 2025
""")

print()
print("=" * 80)
print("TEST COMPLETE - Combined with Part 1 results for full POC report")
print("=" * 80)
print()

print("📝 Next Steps:")
if complexity == "HIGH" and gqa_op_count > 0:
    print("   1. Share these results in JIRA with stakeholders")
    print("   2. Propose Type-based API (Option 2) as MVP")
    print("   3. Address GQA CPU support blocker with OpenVINO team")
    print("   4. Plan implementation timeline (2-3 weeks for Phase 1)")
elif 'results' in locals():
    print("   1. Share these results in JIRA with stakeholders")
    print("   2. Get approval for design approach (Hybrid or Type-based)")
    print("   3. Begin implementation in OVEP")
    print("   4. Start with Phase 1: Type-based API")
else:
    print("   1. Debug compilation/inference failures")
    print("   2. Verify OpenVINO version and device support")
    print("   3. Re-run tests after fixing blockers")
