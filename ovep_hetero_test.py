"""
OVEP HETERO Affinity POC - Part 1: Test Automatic HETERO Mode via OVEP

This script tests if HETERO mode works through ONNX Runtime's OpenVINO EP
with automatic device assignment.

Purpose:
    - Verify HETERO:NPU,CPU works through OVEP
    - Identify which scenario (A/B/C) applies to your setup
    - Generate visualization files to understand device assignment

Requirements:
    pip install onnxruntime-openvino openvino-dev onnx

Author: Jaswanth Gannamaneni
Date: October 2025
JIRA: [POC] Support for HETERO affinity in OVEP
"""

import onnxruntime as ort
import numpy as np
import sys
import os
from pathlib import Path

# ============================================================================
# CONFIGURATION - CHANGE THIS TO YOUR MODEL PATH
# ============================================================================
MODEL_PATH = "path/to/your/psu0_model.onnx"  # ← CHANGE THIS!

# ============================================================================
# Test Scenarios
# ============================================================================
print("=" * 80)
print("OVEP HETERO Affinity POC - Part 1: Automatic HETERO Test")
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

# Load model to get input shape
try:
    import onnx
    onnx_model = onnx.load(MODEL_PATH)
    graph = onnx_model.graph

    # Get input shapes
    print("Model Inputs:")
    input_shapes = {}
    for input_tensor in graph.input:
        name = input_tensor.name
        shape = [dim.dim_value if dim.dim_value > 0 else 1
                 for dim in input_tensor.type.tensor_type.shape.dim]
        input_shapes[name] = shape
        print(f"  - {name}: {shape}")
    print()

    # Get output names
    print("Model Outputs:")
    for output_tensor in graph.output:
        print(f"  - {output_tensor.name}")
    print()

except Exception as e:
    print(f"⚠️  Warning: Could not load ONNX model metadata: {e}")
    print("   Will use dummy input shapes")
    input_shapes = None
    print()

# ============================================================================
# Helper Functions
# ============================================================================

def create_dummy_inputs(session):
    """Create dummy input tensors for the session"""
    inputs = {}
    for input_meta in session.get_inputs():
        shape = input_meta.shape
        # Handle dynamic dimensions
        concrete_shape = [dim if isinstance(dim, int) and dim > 0 else 1
                         for dim in shape]

        # Create random input
        if input_meta.type == 'tensor(float)':
            inputs[input_meta.name] = np.random.randn(*concrete_shape).astype(np.float32)
        elif input_meta.type == 'tensor(float16)':
            inputs[input_meta.name] = np.random.randn(*concrete_shape).astype(np.float16)
        elif input_meta.type == 'tensor(int64)':
            inputs[input_meta.name] = np.random.randint(0, 100, concrete_shape).astype(np.int64)
        elif input_meta.type == 'tensor(int32)':
            inputs[input_meta.name] = np.random.randint(0, 100, concrete_shape).astype(np.int32)
        else:
            print(f"⚠️  Unknown input type: {input_meta.type}, using float32")
            inputs[input_meta.name] = np.random.randn(*concrete_shape).astype(np.float32)

    return inputs

def run_inference_test(provider_name, provider_options):
    """Run inference with given provider options"""
    try:
        # Create session
        providers = [(provider_name, provider_options)]
        print(f"Creating session with options: {provider_options}")

        session = ort.InferenceSession(MODEL_PATH, providers=providers)

        # Create inputs
        inputs = create_dummy_inputs(session)

        # Run inference
        print("Running inference...")
        outputs = session.run(None, inputs)

        print(f"✅ SUCCESS: Inference completed")
        print(f"   Output shapes: {[o.shape for o in outputs]}")
        return True, None

    except Exception as e:
        error_msg = str(e)
        print(f"❌ FAILED: {error_msg}")
        return False, error_msg

# ============================================================================
# Test 1: NPU Only (Baseline)
# ============================================================================
print("=" * 80)
print("TEST 1: NPU Only (Baseline)")
print("=" * 80)
print("Purpose: Verify NPU works and identify operations that fail")
print()

test1_result, test1_error = run_inference_test(
    "OpenVINOExecutionProvider",
    {"device_type": "NPU"}
)
print()

# ============================================================================
# Test 2: HETERO:NPU,CPU (Automatic Affinity)
# ============================================================================
print("=" * 80)
print("TEST 2: HETERO:NPU,CPU (Automatic Affinity)")
print("=" * 80)
print("Purpose: Test if OpenVINO automatically assigns unsupported ops to CPU")
print()

test2_result, test2_error = run_inference_test(
    "OpenVINOExecutionProvider",
    {"device_type": "HETERO:NPU,CPU"}
)
print()

# ============================================================================
# Test 3: CPU Only (Baseline)
# ============================================================================
print("=" * 80)
print("TEST 3: CPU Only (Baseline)")
print("=" * 80)
print("Purpose: Verify CPU can run all operations (including GQA)")
print()

test3_result, test3_error = run_inference_test(
    "OpenVINOExecutionProvider",
    {"device_type": "CPU"}
)
print()

# ============================================================================
# Scenario Analysis
# ============================================================================
print("=" * 80)
print("SCENARIO ANALYSIS")
print("=" * 80)
print()

print("Test Results Summary:")
print(f"  Test 1 (NPU Only):        {'✅ PASS' if test1_result else '❌ FAIL'}")
print(f"  Test 2 (HETERO:NPU,CPU):  {'✅ PASS' if test2_result else '❌ FAIL'}")
print(f"  Test 3 (CPU Only):        {'✅ PASS' if test3_result else '❌ FAIL'}")
print()

# Determine scenario
if test2_result and test3_result:
    scenario = "A"
    scenario_desc = "Everything Works! ✅"
    analysis = """
    ✅ SCENARIO A: Automatic HETERO mode works perfectly!

    What this means:
      - HETERO mode successfully assigned operations to NPU and CPU
      - GQA operations are supported on CPU
      - Automatic device assignment is working

    Next Steps:
      1. Run Part 2 (ov_manual_affinity_test.py) to understand node mapping
      2. Design OVEP API for manual affinity control
      3. Implement Type-based API (Option 2) as MVP

    Recommendation: Proceed with full implementation (Phase 1)
    """

elif not test3_result:
    scenario = "B"
    scenario_desc = "GQA CPU Support Missing ⚠️"
    analysis = """
    ⚠️  SCENARIO B: GQA operations not supported on CPU

    What this means:
      - CPU cannot execute GQA operations (Preetha's finding confirmed)
      - HETERO mode cannot fall back to CPU for GQA
      - This is a blocker for the POC use case

    Error Analysis:
    """ + (f"    {test3_error}" if test3_error else "    (See error above)")

    analysis += """

    Next Steps:
      1. Report this blocker to OpenVINO team
      2. Check OpenVINO roadmap for GQA CPU support
      3. Coordinate with Sean's Phi model work
      4. Consider alternative test operations (MatMul, Conv, etc.)

    Recommendation: Wait for OpenVINO GQA CPU support OR test with different ops
    """

elif not test2_result and test3_result:
    scenario = "C"
    scenario_desc = "HETERO Mode Issue 🐛"
    analysis = """
    🐛 SCENARIO C: HETERO mode not working through OVEP

    What this means:
      - CPU can execute all operations (including GQA)
      - But HETERO mode through OVEP is failing
      - This indicates an OVEP or OpenVINO configuration issue

    Error Analysis:
    """ + (f"    {test2_error}" if test2_error else "    (See error above)")

    analysis += """

    Next Steps:
      1. Run Part 2 (ov_manual_affinity_test.py) with OpenVINO direct
      2. Debug OVEP HETERO implementation in basic_backend.cc
      3. Check device_type parsing in openvino_provider_factory.cc:72-88
      4. Verify OpenVINO version compatibility

    Recommendation: Debug OVEP HETERO support before implementing manual affinity
    """

else:  # test1_result but not test2 and not test3
    scenario = "D"
    scenario_desc = "Unexpected State 🤔"
    analysis = """
    🤔 SCENARIO D: Unexpected test results

    What this means:
      - NPU works but both HETERO and CPU fail
      - This is unusual and needs investigation

    Next Steps:
      1. Check error messages for clues
      2. Verify OpenVINO installation
      3. Test with simpler models

    Recommendation: Investigate environment setup
    """

print(f"🎯 Identified Scenario: {scenario} - {scenario_desc}")
print(analysis)
print()

# ============================================================================
# Visualization Check
# ============================================================================
print("=" * 80)
print("VISUALIZATION FILES")
print("=" * 80)
print()
print("OpenVINO may have generated visualization files (.dot, .xml, .bin)")
print("Check your current directory for:")
print("  - hetero_affinity_*.dot (device assignment visualization)")
print("  - *.xml/*.bin (OpenVINO IR files)")
print()
print("To visualize .dot files:")
print("  dot -Tpng hetero_affinity.dot -o hetero_affinity.png")
print()

# List any generated files
current_dir = Path(".")
viz_files = list(current_dir.glob("*.dot")) + list(current_dir.glob("*.xml"))
if viz_files:
    print("Found visualization files:")
    for f in viz_files:
        print(f"  - {f.name}")
else:
    print("ℹ️  No visualization files found in current directory")
print()

# ============================================================================
# Summary for JIRA
# ============================================================================
print("=" * 80)
print("SUMMARY FOR JIRA TICKET")
print("=" * 80)
print()
print(f"""
## Part 1 Results: OVEP Automatic HETERO Test

**Scenario Identified:** {scenario} - {scenario_desc}

**Test Results:**
- NPU Only: {'PASS ✅' if test1_result else 'FAIL ❌'}
- HETERO:NPU,CPU: {'PASS ✅' if test2_result else 'FAIL ❌'}
- CPU Only: {'PASS ✅' if test3_result else 'FAIL ❌'}

**Findings:**
{analysis.strip()}

**Test Environment:**
- ONNX Runtime Version: {ort.__version__}
- Model: {Path(MODEL_PATH).name}
- Date: October 2025

**Next Action:**
{"Run Part 2 (ov_manual_affinity_test.py)" if scenario in ["A", "C"] else "Address blocker before Part 2"}
""")

print()
print("=" * 80)
print("TEST COMPLETE - Save this output for your JIRA report!")
print("=" * 80)
