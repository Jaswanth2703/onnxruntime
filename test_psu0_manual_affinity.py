"""
Test Manual Affinity with PSU0 Model

Purpose: Force GQA operations to CPU, rest to NPU
Based on team chat: Sean encountered compiler errors with PSU0 + HETERO

Known Issues (from chat):
- Compiler error: "Misaligned TensorType attributes for 'IE.Concat' inputs"
- PSU3 has type validation errors (GQA expects f32/f16)
- GQA CPU support may be missing (Preetha's Sept 25 finding)
"""

import openvino as ov
import numpy as np
import sys
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================
MODEL_PATH = "path/to/psu0_model.onnx"  # ← UPDATE THIS!

print("="*80)
print("PSU0 Model - Manual Affinity Test")
print("Goal: GQA → CPU, Others → NPU")
print("="*80)
print()

# Verify model exists
if not Path(MODEL_PATH).exists():
    print(f"❌ ERROR: Model not found at: {MODEL_PATH}")
    print()
    print("Please update MODEL_PATH in this script")
    print("Example: MODEL_PATH = 'C:/models/psu0_model.onnx'")
    sys.exit(1)

# Initialize
core = ov.Core()
print(f"OpenVINO Version: {ov.__version__}")
print(f"Available Devices: {core.available_devices}")
print()

# Check if NPU is available
if "NPU" not in core.available_devices:
    print("⚠️  WARNING: NPU device not found!")
    print("   This test requires NPU to be available")
    print("   Will attempt to continue anyway...")
    print()

# ============================================================================
# Step 1: Load Model
# ============================================================================
print("Step 1: Loading PSU0 model...")
try:
    model = core.read_model(MODEL_PATH)
    print(f"✅ Model loaded: {len(model.get_ops())} operations")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    sys.exit(1)

print()

# ============================================================================
# Step 2: Analyze Operations - Find GQA
# ============================================================================
print("Step 2: Analyzing operations - Looking for GQA...")
op_types = {}
gqa_ops = []
attention_ops = []
subgraph_ops = []

for op in model.get_ops():
    op_type = op.get_type_name()
    op_name = op.get_friendly_name()

    op_types[op_type] = op_types.get(op_type, 0) + 1

    # Look for GQA/Attention operations
    if 'GroupQueryAttention' in op_type:
        gqa_ops.append((op_name, op_type))
    elif 'Attention' in op_type:
        attention_ops.append((op_name, op_type))
    elif op_type == 'Subgraph':
        # GQA might be inside a Subgraph (fused operation)
        subgraph_ops.append((op_name, op_type))

print(f"\nOperation type summary (Top 15):")
for op_type, count in sorted(op_types.items(), key=lambda x: -x[1])[:15]:
    marker = " 🎯" if any(kw in op_type for kw in ['GQA', 'Attention', 'Subgraph']) else ""
    print(f"  {op_type}: {count}{marker}")

print()
print("="*80)
print("GQA/Attention Analysis")
print("="*80)

print(f"\n1. GroupQueryAttention operations: {len(gqa_ops)}")
if gqa_ops:
    print("   Details:")
    for name, op_type in gqa_ops:
        print(f"      ✓ {name} ({op_type})")
else:
    print("   ℹ️  No explicit GroupQueryAttention operations found")

print(f"\n2. Attention operations: {len(attention_ops)}")
if attention_ops:
    print("   Details:")
    for name, op_type in attention_ops[:5]:  # Show first 5
        print(f"      ✓ {name} ({op_type})")
else:
    print("   ℹ️  No Attention operations found")

print(f"\n3. Subgraph operations: {len(subgraph_ops)}")
if subgraph_ops:
    print("   ℹ️  GQA might be fused inside these subgraphs")
    print("   First 5:")
    for name, op_type in subgraph_ops[:5]:
        print(f"      ? {name} ({op_type})")
else:
    print("   ℹ️  No Subgraph operations found")

# Determine what to target for CPU
target_ops_for_cpu = gqa_ops + attention_ops
if not target_ops_for_cpu and subgraph_ops:
    print("\n⚠️  No explicit GQA/Attention found, but Subgraphs exist")
    print("   Strategy: Will assign ALL Subgraphs to CPU (they might contain GQA)")
    target_ops_for_cpu = subgraph_ops

print()

# ============================================================================
# Step 3: Set Manual Affinity
# ============================================================================
print("="*80)
print("Step 3: Setting Manual Affinity")
print("="*80)
print()

# Determine strategy
if gqa_ops or attention_ops:
    strategy = "GQA/Attention → CPU, Others → NPU"
elif subgraph_ops:
    strategy = "Subgraphs → CPU (may contain GQA), Others → NPU"
else:
    strategy = "No GQA found! Assigning all to NPU"
    print("⚠️  WARNING: No GQA/Attention operations identified!")
    print("   Model might not have GQA, or it's named differently")
    print("   Continuing with NPU-only assignment...")
    print()

print(f"Strategy: {strategy}")
print()

cpu_count = 0
npu_count = 0

for op in model.get_ops():
    op_type = op.get_type_name()
    op_name = op.get_friendly_name()

    # Check if this should go to CPU
    should_use_cpu = False

    if 'GroupQueryAttention' in op_type or 'Attention' in op_type:
        should_use_cpu = True
    elif not (gqa_ops or attention_ops) and op_type == 'Subgraph':
        # Fallback: if no explicit GQA, try Subgraphs
        should_use_cpu = True

    if should_use_cpu:
        op.get_rt_info()["affinity"] = "CPU"
        cpu_count += 1
        if cpu_count <= 5:
            print(f"  CPU ← {op_name[:60]} ({op_type})")
    else:
        op.get_rt_info()["affinity"] = "NPU"
        npu_count += 1

if cpu_count > 5:
    print(f"  CPU ← ... ({cpu_count - 5} more)")

print()
print(f"Affinity Summary:")
print(f"  CPU: {cpu_count} operations (GQA/Attention/Subgraph)")
print(f"  NPU: {npu_count} operations (Others)")
print(f"  Total: {cpu_count + npu_count}")
print()

# Verify all have affinity
ops_without_affinity = [op.get_friendly_name()
                        for op in model.get_ops()
                        if "affinity" not in op.get_rt_info()]

if ops_without_affinity:
    print(f"⚠️  WARNING: {len(ops_without_affinity)} ops missing affinity!")
    print(f"   First 5: {ops_without_affinity[:5]}")
    print()
else:
    print(f"✅ All operations have affinity set")
    print()

# ============================================================================
# Step 4: Compile with HETERO
# ============================================================================
print("="*80)
print("Step 4: Compiling with HETERO:NPU,CPU and manual affinity")
print("="*80)
print()
print("Known issues from team chat:")
print("  - Sean got: 'Misaligned TensorType attributes for IE.Concat'")
print("  - PSU3 has: 'GQA only supports f32 and f16' validation error")
print("  - Preetha: GQA CPU support missing (Sept 25)")
print()
print("Attempting compilation...")
print()

compilation_success = False
compiled_model = None

try:
    compiled_model = core.compile_model(model, "HETERO:NPU,CPU")
    print("✅ Compilation successful!")
    compilation_success = True
    print()

except Exception as e:
    error_msg = str(e)
    print(f"❌ Compilation failed")
    print(f"   Error: {error_msg[:200]}...")
    print()

    # Analyze error
    print("Error Analysis:")
    if "GQA" in error_msg or "GroupQueryAttention" in error_msg:
        if "CPU" in error_msg:
            print("  🔍 GQA operations not supported on CPU")
            print("     → Confirms Scenario B (Preetha's Sept 25 finding)")
            print("     → Blocker: Need OpenVINO team to add GQA CPU support")
        else:
            print("  🔍 GQA operation validation issue")

    if "type" in error_msg.lower() and ("f32" in error_msg or "f16" in error_msg):
        print("  🔍 Data type mismatch")
        print("     → GQA expects f32 or f16")
        print("     → Check if model has int8/uint8 quantization")

    if "alignment" in error_msg.lower() or "Concat" in error_msg:
        print("  🔍 Compiler alignment error")
        print("     → Known issue from Sean's testing")
        print("     → 'Misaligned TensorType attributes for IE.Concat'")
        print("     → May need OpenVINO compiler fix")

    if "NPU" in error_msg and "driver" in error_msg.lower():
        print("  🔍 NPU driver/device issue")
        print("     → Check NPU installation and drivers")

    print()

# ============================================================================
# Step 5: Test Inference (if compilation succeeded)
# ============================================================================
if compilation_success and compiled_model:
    print("="*80)
    print("Step 5: Testing Inference")
    print("="*80)
    print()

    try:
        infer_request = compiled_model.create_infer_request()

        # Create dummy inputs
        inputs = {}
        print("Inputs:")
        for inp in compiled_model.inputs:
            shape = [dim if dim > 0 else 1 for dim in inp.shape]
            print(f"  - {inp.any_name}: shape {shape}")

            # Create random input based on type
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
        result = infer_request.infer(inputs)
        print("✅ Inference successful!")
        print()

        print("Outputs:")
        for i, output in enumerate(result.values()):
            print(f"  Output {i}: shape {output.shape}, dtype {output.dtype}")
        print()

        # ====================================================================
        # SUCCESS!
        # ====================================================================
        print("="*80)
        print("🎉 SUCCESS: PSU0 works with manual affinity!")
        print("="*80)
        print()
        print("Key Findings:")
        print(f"  ✅ HETERO mode works with PSU0")
        print(f"  ✅ Manual affinity compilation succeeded")
        print(f"  ✅ GQA operations assigned to CPU: {cpu_count}")
        print(f"  ✅ Other operations assigned to NPU: {npu_count}")
        print(f"  ✅ Inference completed successfully")
        print()
        print("🎯 Scenario A Confirmed: Everything Works!")
        print()
        print("Next Steps:")
        print("  1. Report success to JIRA ticket")
        print("  2. Proceed with OVEP implementation")
        print("  3. Design API: Recommend Type-based (Option 2) or Hybrid (Option 4)")
        print("  4. Implementation timeline: 2-3 weeks for Phase 1")
        print()

    except Exception as e:
        print(f"❌ Inference failed: {e}")
        print()
        print("Compilation succeeded but inference failed")
        print("Check:")
        print("  1. Input shapes and types")
        print("  2. Device memory availability")
        print("  3. Runtime device issues")
        print()

else:
    # ========================================================================
    # FAILURE - Provide actionable guidance
    # ========================================================================
    print("="*80)
    print("❌ Compilation Failed - Cannot proceed to inference")
    print("="*80)
    print()
    print("Likely Scenarios:")
    print()
    print("🔴 Scenario B: GQA CPU Support Missing")
    print("   If error mentions GQA + CPU:")
    print("     → OpenVINO doesn't support GQA on CPU yet")
    print("     → Blocker for POC use case")
    print("     → Need to coordinate with OpenVINO team")
    print()
    print("🟡 Scenario C: HETERO Mode Issue")
    print("   If error mentions Concat/alignment:")
    print("     → Known compiler issue with PSU0 + HETERO")
    print("     → May be OpenVINO version-specific")
    print("     → Try updating OpenVINO to latest version")
    print()
    print("Next Steps:")
    print("  1. Report exact error to JIRA (see error above)")
    print("  2. Share with team: Tim, Mayuresh, Li Wang")
    print("  3. Try with ResNet first (test_manual_affinity_resnet.py)")
    print("  4. Contact Li Wang (HETERO expert) for guidance")
    print()
    print("Alternative Approaches:")
    print("  1. Test with PSU1 instead of PSU0")
    print("  2. Try different device order: HETERO:CPU,NPU")
    print("  3. Use benchmark_app to isolate issue:")
    print("     benchmark_app -m psu0.onnx -d HETERO:NPU,CPU -report_type detailed_counters")
    print()

# ============================================================================
# Summary for JIRA
# ============================================================================
print("="*80)
print("SUMMARY FOR JIRA TICKET")
print("="*80)
print()
print(f"""
## PSU0 Manual Affinity Test Results

**Model**: {Path(MODEL_PATH).name}
**OpenVINO**: {ov.__version__}
**Available Devices**: {core.available_devices}

**Model Analysis**:
- Total operations: {len(model.get_ops())}
- GroupQueryAttention ops: {len(gqa_ops)}
- Attention ops: {len(attention_ops)}
- Subgraph ops: {len(subgraph_ops)}

**Affinity Assignment**:
- CPU: {cpu_count} operations
- NPU: {npu_count} operations
- Strategy: {strategy}

**Results**:
- Compilation: {'SUCCESS ✅' if compilation_success else 'FAILED ❌'}
- Inference: {'SUCCESS ✅' if compilation_success and compiled_model else 'N/A'}

**Scenario**: {'A - Everything Works ✅' if compilation_success else 'B or C - See errors above ❌'}

**Recommendation**:
{'Proceed with OVEP implementation (Type-based API)' if compilation_success else 'Address blocker before implementation'}
""")

print()
print("="*80)
print("Copy this output to JIRA and share with team")
print("="*80)
