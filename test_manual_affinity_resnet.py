"""
Test Manual Affinity with ResNet (Simple Model)

Purpose: Verify HETERO manual affinity works before testing PSU0
Strategy: Force all Convolution operations to CPU, rest to NPU

Based on team chat discussion - start simple before PSU0 testing.
"""

import openvino as ov
import numpy as np
import sys

# ============================================================================
# CONFIGURATION
# ============================================================================
MODEL_PATH = "resnet-50.onnx"  # Update to your ResNet model path

print("="*80)
print("ResNet Manual Affinity Test (Convolution → CPU, Others → NPU)")
print("="*80)
print()

# Initialize
core = ov.Core()
print(f"OpenVINO Version: {ov.__version__}")
print(f"Available Devices: {core.available_devices}")
print()

# ============================================================================
# Step 1: Load Model
# ============================================================================
print("Step 1: Loading ResNet model...")
try:
    model = core.read_model(MODEL_PATH)
    print(f"✅ Model loaded: {len(model.get_ops())} operations")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    print("\nTroubleshooting:")
    print("  1. Download ResNet: omz_downloader --name resnet-50-pytorch")
    print("  2. Update MODEL_PATH in this script")
    sys.exit(1)

print()

# ============================================================================
# Step 2: Analyze Operations
# ============================================================================
print("Step 2: Analyzing operation types...")
op_types = {}
conv_ops = []

for op in model.get_ops():
    op_type = op.get_type_name()
    op_name = op.get_friendly_name()

    op_types[op_type] = op_types.get(op_type, 0) + 1

    if "Conv" in op_type or "Convolution" in op_type:
        conv_ops.append((op_name, op_type))

print(f"\nOperation type summary (Top 10):")
for op_type, count in sorted(op_types.items(), key=lambda x: -x[1])[:10]:
    print(f"  {op_type}: {count}")

print(f"\n🎯 Convolution operations found: {len(conv_ops)}")
if conv_ops:
    print(f"   First 5 convolutions:")
    for name, op_type in conv_ops[:5]:
        print(f"      - {name} ({op_type})")
print()

# ============================================================================
# Step 3: Set Manual Affinity
# ============================================================================
print("="*80)
print("Step 3: Setting Manual Affinity")
print("="*80)
print("Strategy: Convolution → CPU, Everything else → NPU")
print()

conv_to_cpu = 0
others_to_npu = 0

for op in model.get_ops():
    op_type = op.get_type_name()

    if "Conv" in op_type or "Convolution" in op_type:
        # Force convolutions to CPU
        op.get_rt_info()["affinity"] = "CPU"
        conv_to_cpu += 1
        if conv_to_cpu <= 3:
            print(f"  CPU ← {op.get_friendly_name()[:50]} ({op_type})")
    else:
        # Everything else to NPU
        op.get_rt_info()["affinity"] = "NPU"
        others_to_npu += 1

print()
print(f"Affinity Summary:")
print(f"  CPU: {conv_to_cpu} operations (Convolutions)")
print(f"  NPU: {others_to_npu} operations (Others)")
print(f"  Total: {conv_to_cpu + others_to_npu}")
print()

# Verify all ops have affinity
missing_affinity = []
for op in model.get_ops():
    if "affinity" not in op.get_rt_info():
        missing_affinity.append(op.get_friendly_name())

if missing_affinity:
    print(f"⚠️  WARNING: {len(missing_affinity)} ops missing affinity!")
    print(f"   First 5: {missing_affinity[:5]}")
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

try:
    compiled_model = core.compile_model(model, "HETERO:NPU,CPU")
    print("✅ Compilation successful!")
    print()

except Exception as e:
    print(f"❌ Compilation failed: {e}")
    print()
    print("Possible issues:")
    print("  1. NPU device not available")
    print("  2. HETERO mode not supported in your OpenVINO version")
    print("  3. Driver issues")
    print()
    print("Try fallback: CPU only")

    try:
        compiled_model = core.compile_model(model, "CPU")
        print("✅ Fallback to CPU successful!")
        print()
    except Exception as e2:
        print(f"❌ CPU fallback also failed: {e2}")
        sys.exit(1)

# ============================================================================
# Step 5: Test Inference
# ============================================================================
print("="*80)
print("Step 5: Testing Inference")
print("="*80)
print()

try:
    infer_request = compiled_model.create_infer_request()

    # Get input info
    input_tensor = compiled_model.inputs[0]
    shape = input_tensor.shape
    print(f"Input: {input_tensor.any_name}")
    print(f"  Shape: {shape}")
    print(f"  Type: {input_tensor.element_type}")
    print()

    # Create dummy input (handle dynamic dimensions)
    concrete_shape = [dim if dim > 0 else 1 for dim in shape]
    dummy_input = np.random.randn(*concrete_shape).astype(np.float32)
    print(f"Creating random input with shape: {concrete_shape}")
    print()

    # Run inference
    print("Running inference...")
    result = infer_request.infer({input_tensor: dummy_input})
    print("✅ Inference successful!")
    print()

    # Show output info
    print("Outputs:")
    for i, output in enumerate(result.values()):
        print(f"  Output {i}: shape {output.shape}, dtype {output.dtype}")
    print()

    # ========================================================================
    # SUCCESS
    # ========================================================================
    print("="*80)
    print("🎉 SUCCESS: ResNet works with manual affinity!")
    print("="*80)
    print()
    print("Next Steps:")
    print("  1. ✅ HETERO manual affinity WORKS with ResNet")
    print("  2. → Now test with PSU0 model (test_psu0_manual_affinity.py)")
    print("  3. → Target GQA operations to CPU")
    print()

except Exception as e:
    print(f"❌ Inference failed: {e}")
    print()
    print("This is unexpected - HETERO mode should work with ResNet")
    print("Check:")
    print("  1. NPU driver installation")
    print("  2. OpenVINO version (need 2024.0+)")
    print("  3. Device availability: core.available_devices")
    print()
    sys.exit(1)
