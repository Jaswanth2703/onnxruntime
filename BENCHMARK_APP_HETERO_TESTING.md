# OpenVINO Benchmark App HETERO Testing Guide

**Based on Team Chat Discussion**
**Date**: October 2025
**Goal**: Test if GQA operations can run on CPU while rest of model runs on NPU

---

## Quick Reference

### Key People & Findings
- **Sean**: Testing benchmark_app with PSU0/PSU3
- **Li Wang**: Expert - provided `-report_type detailed_counters` solution
- **Mayuresh**: Recommended starting with ResNet before PSU0
- **Tim**: Overall coordination

### Chat Key Findings
1. ✅ `-report_type detailed_counters` gives full layer names in CSV
2. ⚠️ PSU3 has GQA type validation errors (expects f32/f16)
3. ⚠️ PSU0 has compiler alignment errors with HETERO:NPU,CPU
4. 💡 Need to start with simpler model (ResNet) first

---

## Prerequisites

```bash
# OpenVINO should be installed
# Check version
python -c "import openvino; print(openvino.__version__)"

# Benchmark app location (example paths):
# Windows: C:\Program Files (x86)\Intel\openvino_2025\tools\benchmark_app\benchmark_app.exe
# Linux: /opt/intel/openvino_2025/tools/benchmark/benchmark_app

# Or use Python version
pip install openvino openvino-dev
```

---

## Phase 1: Baseline Tests (Simple Model)

### Step 1.1: Test ResNet on NPU Only
```bash
# Download ResNet (or use your own)
# omz_downloader --name resnet-50-pytorch

benchmark_app -m resnet-50.onnx -d NPU -report_type detailed_counters
```

**What to check:**
- Does it run successfully?
- Check `benchmark_detailed_counters_report.csv` for full layer names

### Step 1.2: Test ResNet on CPU Only
```bash
benchmark_app -m resnet-50.onnx -d CPU -report_type detailed_counters
```

**What to check:**
- Does it run successfully?
- Compare performance with NPU

### Step 1.3: Test ResNet with HETERO (Automatic Mode)
```bash
# NPU as primary, CPU as fallback
benchmark_app -m resnet-50.onnx -d HETERO:NPU,CPU -report_type detailed_counters

# CPU as primary, NPU as fallback (inverse)
benchmark_app -m resnet-50.onnx -d HETERO:CPU,NPU -report_type detailed_counters
```

**What to check:**
- Does HETERO mode work?
- Which device runs which layers? (check CSV)
- Any compiler errors?

---

## Phase 2: Manual Affinity with ResNet

### Step 2.1: Analyze Layer Types
```bash
# Run with detailed counters to see all layers
benchmark_app -m resnet-50.onnx -d CPU -report_type detailed_counters

# Check the CSV file
head benchmark_detailed_counters_report.csv
```

**Example output:**
```
layerName,execStatus,layerType,execType,realTime,cpuTime
conv1,EXECUTED,Convolution,jit_avx2_f32,5.234,5.234
pool1,EXECUTED,Pooling,jit_avx2_f32,1.123,1.123
...
```

### Step 2.2: Force Specific Layers to CPU

According to OpenVINO docs, manual affinity requires Python API. Create this script:

**`test_manual_affinity_resnet.py`**:
```python
import openvino as ov
import numpy as np

# Initialize
core = ov.Core()
model_path = "resnet-50.onnx"

# Read model
print("Loading model...")
model = core.read_model(model_path)

# Print all operations
print(f"\nTotal operations: {len(model.get_ops())}")
print("\nOperation types:")
op_types = {}
for op in model.get_ops():
    op_type = op.get_type_name()
    op_types[op_type] = op_types.get(op_type, 0) + 1
for op_type, count in sorted(op_types.items()):
    print(f"  {op_type}: {count}")

# Manual Affinity: Force all Convolution ops to CPU, rest to NPU
print("\n" + "="*80)
print("Setting Manual Affinity: Convolution → CPU, Others → NPU")
print("="*80)

conv_count = 0
npu_count = 0

for op in model.get_ops():
    op_type = op.get_type_name()

    if "Conv" in op_type:
        # Force convolutions to CPU
        op.get_rt_info()["affinity"] = "CPU"
        conv_count += 1
        if conv_count <= 3:
            print(f"  CPU ← {op.get_friendly_name()} ({op_type})")
    else:
        # Everything else to NPU
        op.get_rt_info()["affinity"] = "NPU"
        npu_count += 1

print(f"\nAffinity Summary:")
print(f"  CPU: {conv_count} operations (Convolutions)")
print(f"  NPU: {npu_count} operations (Others)")

# Verify all ops have affinity
missing_affinity = []
for op in model.get_ops():
    if "affinity" not in op.get_rt_info():
        missing_affinity.append(op.get_friendly_name())

if missing_affinity:
    print(f"\n⚠️  WARNING: {len(missing_affinity)} ops missing affinity!")
else:
    print(f"\n✅ All operations have affinity set")

# Compile with HETERO
print("\nCompiling with HETERO:NPU,CPU...")
try:
    compiled_model = core.compile_model(model, "HETERO:NPU,CPU")
    print("✅ Compilation successful!")

    # Create dummy input
    print("\nRunning inference...")
    infer_request = compiled_model.create_infer_request()

    # Get input shape
    input_tensor = compiled_model.inputs[0]
    shape = input_tensor.shape
    print(f"  Input shape: {shape}")

    # Create random input
    dummy_input = np.random.randn(*shape).astype(np.float32)

    # Run inference
    result = infer_request.infer({input_tensor: dummy_input})
    print("✅ Inference successful!")

    # Get output
    output = list(result.values())[0]
    print(f"  Output shape: {output.shape}")

except Exception as e:
    print(f"❌ Failed: {e}")
```

**Run it:**
```bash
python test_manual_affinity_resnet.py
```

---

## Phase 3: PSU0 Model Testing

### Step 3.1: PSU0 Baseline Tests
```bash
# Test NPU only
benchmark_app -m psu0_model.onnx -d NPU -report_type detailed_counters

# Test CPU only (check if GQA works on CPU)
benchmark_app -m psu0_model.onnx -d CPU -report_type detailed_counters

# Test automatic HETERO
benchmark_app -m psu0_model.onnx -d HETERO:NPU,CPU -report_type detailed_counters
```

**Known Issues from Chat:**
- ❌ Sean got compiler error with PSU0 + HETERO:NPU,CPU:
  ```
  error: Misaligned TensorType attributes for 'IE.Concat' inputs
  LLVM ERROR: Failed to infer result type(s).
  ```

### Step 3.2: Analyze PSU0 Layer Report

```bash
# After running with -report_type detailed_counters
# Open the CSV file
cat benchmark_detailed_counters_report.csv | grep -i "gqa\|attention"

# Or in Python
python << EOF
import pandas as pd
df = pd.read_csv('benchmark_detailed_counters_report.csv')
print("All layer types:")
print(df['layerType'].value_counts())
print("\nGQA/Attention layers:")
print(df[df['layerName'].str.contains('GQA|attention|Attention', case=False, na=False)])
EOF
```

### Step 3.3: PSU0 Manual Affinity (Python)

**`test_psu0_manual_affinity.py`**:
```python
import openvino as ov
import numpy as np
import sys

# Initialize
core = ov.Core()
model_path = "psu0_model.onnx"  # Update path!

print("="*80)
print("PSU0 Model - Manual Affinity Test (GQA → CPU, Others → NPU)")
print("="*80)

# Read model
print("\nLoading PSU0 model...")
try:
    model = core.read_model(model_path)
    print(f"✅ Model loaded: {len(model.get_ops())} operations")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    sys.exit(1)

# Analyze operations
print("\nAnalyzing operations...")
op_types = {}
gqa_ops = []

for op in model.get_ops():
    op_type = op.get_type_name()
    op_name = op.get_friendly_name()

    op_types[op_type] = op_types.get(op_type, 0) + 1

    # Look for GQA/Attention operations
    if any(keyword in op_type for keyword in ['GroupQueryAttention', 'Attention', 'GQA']):
        gqa_ops.append((op_name, op_type))

print(f"\nOperation type summary:")
for op_type, count in sorted(op_types.items(), key=lambda x: -x[1])[:15]:
    print(f"  {op_type}: {count}")

print(f"\n🎯 GQA/Attention operations found: {len(gqa_ops)}")
if gqa_ops:
    print("   Detailed list:")
    for name, op_type in gqa_ops:
        print(f"      - {name} ({op_type})")
else:
    print("   ⚠️  No GQA operations found in model!")
    print("   Searching for 'Subgraph' type (GQA might be fused)...")

    subgraphs = [(op.get_friendly_name(), op.get_type_name())
                 for op in model.get_ops()
                 if op.get_type_name() == 'Subgraph']

    if subgraphs:
        print(f"   Found {len(subgraphs)} Subgraph operations (may contain GQA)")

# Set manual affinity
print("\n" + "="*80)
print("Setting Manual Affinity")
print("="*80)

gqa_to_cpu = 0
others_to_npu = 0

for op in model.get_ops():
    op_type = op.get_type_name()

    # Check if GQA/Attention
    is_gqa = any(keyword in op_type for keyword in ['GroupQueryAttention', 'Attention', 'GQA'])

    if is_gqa:
        op.get_rt_info()["affinity"] = "CPU"
        gqa_to_cpu += 1
    else:
        op.get_rt_info()["affinity"] = "NPU"
        others_to_npu += 1

print(f"✅ Affinity set:")
print(f"   CPU: {gqa_to_cpu} operations (GQA/Attention)")
print(f"   NPU: {others_to_npu} operations (Others)")
print(f"   Total: {gqa_to_cpu + others_to_npu}")

# Verify all have affinity
ops_without_affinity = [op.get_friendly_name()
                        for op in model.get_ops()
                        if "affinity" not in op.get_rt_info()]

if ops_without_affinity:
    print(f"\n⚠️  {len(ops_without_affinity)} ops missing affinity!")
    print(f"   Examples: {ops_without_affinity[:5]}")
else:
    print(f"\n✅ All operations have affinity set")

# Compile model
print("\n" + "="*80)
print("Compiling with HETERO:NPU,CPU and manual affinity")
print("="*80)

try:
    compiled_model = core.compile_model(model, "HETERO:NPU,CPU")
    print("✅ Compilation successful!")

    # Try inference
    print("\nTesting inference...")
    infer_request = compiled_model.create_infer_request()

    # Create dummy inputs
    inputs = {}
    for inp in compiled_model.inputs:
        shape = [dim if dim > 0 else 1 for dim in inp.shape]
        inputs[inp] = np.random.randn(*shape).astype(np.float32)
        print(f"  Input: {inp.any_name}, shape: {shape}")

    # Run
    result = infer_request.infer(inputs)
    print("\n✅ Inference successful!")

    for i, output in enumerate(result.values()):
        print(f"  Output {i}: shape {output.shape}")

    print("\n" + "="*80)
    print("🎉 SUCCESS: PSU0 runs with manual affinity (GQA → CPU)!")
    print("="*80)

except Exception as e:
    error_msg = str(e)
    print(f"\n❌ FAILED: {error_msg}")

    # Analyze error
    if "GQA" in error_msg or "GroupQueryAttention" in error_msg:
        if "CPU" in error_msg:
            print("\n💡 Analysis: GQA not supported on CPU")
            print("   → Blocker confirmed (from Preetha's Sept 25 finding)")
            print("   → Need OpenVINO team to add GQA CPU support")
        else:
            print("\n💡 Analysis: GQA operation issue")

    if "type" in error_msg.lower() and ("f32" in error_msg or "f16" in error_msg):
        print("\n💡 Analysis: Data type mismatch")
        print("   → GQA expects f32 or f16")
        print("   → Check model quantization settings")

    if "alignment" in error_msg.lower() or "concat" in error_msg.lower():
        print("\n💡 Analysis: Compiler alignment error")
        print("   → Known issue with PSU0 + HETERO (from Sean's testing)")
        print("   → May need OpenVINO compiler fix")

    print("\n" + "="*80)
    print("See error details above for JIRA reporting")
    print("="*80)
```

**Run it:**
```bash
python test_psu0_manual_affinity.py
```

---

## Phase 4: PSU3 Model Testing

### Known Issue from Chat
Sean got this error with PSU3:
```
While validating ONNX node '<Node(GroupQueryAttention): attention_l0>':
Check 'element_type == element::f32 || element_type == element::f16' failed
GroupQueryAttention only supports f32 and f16
```

### Step 4.1: Check PSU3 Data Types

**`check_psu3_types.py`**:
```python
import onnx
import openvino as ov

model_path = "psu3_model.onnx"

# Load ONNX model
print("Loading ONNX model...")
onnx_model = onnx.load(model_path)

# Check input/output types
print("\nInput types:")
for inp in onnx_model.graph.input:
    elem_type = inp.type.tensor_type.elem_type
    type_name = onnx.TensorProto.DataType.Name(elem_type)
    print(f"  {inp.name}: {type_name}")

print("\nOutput types:")
for out in onnx_model.graph.output:
    elem_type = out.type.tensor_type.elem_type
    type_name = onnx.TensorProto.DataType.Name(elem_type)
    print(f"  {out.name}: {type_name}")

# Check GQA node types
print("\nGQA node types:")
for node in onnx_model.graph.node:
    if 'GQA' in node.op_type or 'Attention' in node.op_type:
        print(f"  {node.name} ({node.op_type}):")
        # Check input types
        for inp in node.input:
            # Find the value_info or initializer
            for vi in onnx_model.graph.value_info:
                if vi.name == inp:
                    elem_type = vi.type.tensor_type.elem_type
                    type_name = onnx.TensorProto.DataType.Name(elem_type)
                    print(f"    Input {inp}: {type_name}")

                    if type_name not in ['FLOAT', 'FLOAT16']:
                        print(f"    ⚠️  WARNING: Unsupported type for GQA!")
```

---

## Analyzing Results

### Reading the CSV Report

```python
import pandas as pd

# Load report
df = pd.read_csv('benchmark_detailed_counters_report.csv')

# Summary
print("Layer execution summary:")
print(df['execStatus'].value_counts())

print("\nLayer types:")
print(df['layerType'].value_counts())

# Find slow layers
print("\nTop 10 slowest layers:")
df_sorted = df.sort_values('realTime', ascending=False)
print(df_sorted[['layerName', 'layerType', 'execType', 'realTime']].head(10))

# GQA layers specifically
print("\nGQA/Attention layers:")
gqa_mask = df['layerName'].str.contains('GQA|attention|Attention', case=False, na=False)
print(df[gqa_mask][['layerName', 'layerType', 'execType', 'realTime']])
```

---

## Summary of Findings from Chat

### What Works ✅
- `-report_type detailed_counters` gives full layer names in CSV
- ResNet should work with HETERO (start here)
- Manual affinity via Python API is documented

### What Doesn't Work ❌
1. **PSU0 + HETERO:NPU,CPU**: Compiler alignment error
2. **PSU3**: GQA type validation error (not f32/f16)
3. **GQA on CPU**: Not supported (Preetha's finding)

### Recommendations from Team
1. **Mayuresh**: Start with ResNet, verify HETERO works
2. **Li Wang**: Use `-report_type detailed_counters` for full names
3. **Follow Manual Affinity Docs**: https://docs.openvino.ai/2025/openvino-workflow/running-inference/inference-devices-and-modes/hetero-execution.html

---

## Quick Commands Reference

```bash
# Basic benchmark test
benchmark_app -m model.onnx -d DEVICE -report_type detailed_counters

# HETERO mode (automatic)
benchmark_app -m model.onnx -d HETERO:NPU,CPU -report_type detailed_counters

# Print performance counters
benchmark_app -m model.onnx -d CPU -pc

# For manual affinity, use Python API (see scripts above)
python test_manual_affinity_resnet.py
python test_psu0_manual_affinity.py
```

---

## Expected Test Results

### If Successful ✅
```
Scenario A: Everything works
- ResNet works with HETERO
- PSU0 works with manual affinity
- GQA runs on CPU
→ Proceed with OVEP implementation
```

### If GQA CPU Blocked ⚠️
```
Scenario B: GQA CPU not supported
- ResNet works with HETERO
- PSU0 compilation fails on GQA CPU
→ Blocker: Wait for OpenVINO GQA CPU support
```

### If HETERO Broken 🐛
```
Scenario C: HETERO mode issues
- ResNet fails with HETERO
- Compiler errors
→ Debug OpenVINO HETERO implementation
```

---

## Next Steps After Testing

1. **Document Results**: Capture all errors and CSV reports
2. **Report to JIRA**: Include scenario, errors, and CSV analysis
3. **Share with Team**: Post findings in chat (Tim, Mayuresh, Li Wang)
4. **Decide on POC**: Based on results, proceed or block

---

**Contact Li Wang for HETERO expertise**
**Contact Mayuresh for OV integration guidance**
