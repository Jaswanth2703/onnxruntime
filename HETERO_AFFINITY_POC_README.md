# OVEP HETERO Affinity Support - POC Test Scripts

**JIRA**: [POC] Support for HETERO affinity in OVEP
**Owner**: Jaswanth Gannamaneni
**Date**: October 2025
**Branch**: `claude/ovep-hetero-affinity-poc-design-011CUchAdTjG5sSiXPxG59pE`

---

## Quick Start

### Prerequisites
```bash
pip install onnxruntime-openvino openvino openvino-dev onnx numpy
```

### Step 1: Update Model Path

Edit **both** test scripts and update the `MODEL_PATH` variable:

```python
MODEL_PATH = "C:/path/to/your/psu0_model.onnx"  # ← Change this!
```

### Step 2: Run Tests

```bash
# Part 1: Test OVEP Automatic HETERO
python ovep_hetero_test.py

# Part 2: Test OpenVINO Manual Affinity
python ov_manual_affinity_test.py
```

---

## What These Scripts Do

### Part 1: `ovep_hetero_test.py` - OVEP Automatic HETERO Test

**Purpose**: Test if HETERO mode works through ONNX Runtime's OpenVINO EP

**Tests**:
1. ✅ NPU Only (baseline)
2. ✅ HETERO:NPU,CPU (automatic affinity)
3. ✅ CPU Only (baseline)

**Output**: Identifies which scenario applies:
- **Scenario A**: Everything works ✅
- **Scenario B**: GQA CPU support missing ⚠️
- **Scenario C**: HETERO mode issue 🐛
- **Scenario D**: Unexpected state 🤔

### Part 2: `ov_manual_affinity_test.py` - Manual Affinity Test

**Purpose**: Understand how manual affinity works in OpenVINO (bypassing OVEP)

**Steps**:
1. Load ONNX model
2. Convert to OpenVINO IR
3. Query automatic device affinity
4. Analyze ONNX→OV node name mapping
5. Set manual affinity (GQA → CPU, others → NPU)
6. Compile and run inference

**Output**:
- Node mapping complexity assessment (LOW/MEDIUM/HIGH)
- Manual affinity feasibility
- Design recommendations for OVEP API

---

## Expected Outcomes

### Best Case (Scenario A)
- ✅ Part 1: All tests pass
- ✅ Part 2: Manual affinity works
- → **Proceed with full implementation**

### GQA Blocker (Scenario B)
- ❌ Part 1: CPU test fails with GQA error
- ❌ Part 2: Compilation fails on GQA CPU
- → **Wait for OpenVINO GQA CPU support**

### HETERO Issue (Scenario C)
- ✅ Part 1: CPU works, HETERO fails
- ✅ Part 2: Manual affinity works
- → **Debug OVEP HETERO implementation first**

---

## Key Files in OVEP Codebase

Based on code analysis, here's where changes would go:

### For Phase 1 Implementation (Type-based API):

**1. Add affinity config to provider options**
- File: `onnxruntime/core/providers/openvino/openvino_provider_factory.cc`
- Location: Lines 133-135 (add new provider option)

**2. Add affinity_by_type field**
- File: `onnxruntime/core/providers/openvino/contexts.h`
- Location: Line 150 (ProviderInfo struct)

**3. Set manual affinity before compilation**
- File: `onnxruntime/core/providers/openvino/backends/basic_backend.cc`
- Location: Between line 113-115 (after CreateOVModel, before CompileModel)
- Insert affinity setting loop:

```cpp
// Line 113: ov_model = CreateOVModel(...)
// INSERT HERE: Loop through ov_model->get_ops() and set rt_info["affinity"]
// Line 114: exe_network_ = OVCore::Get()->CompileModel(...)
```

**Critical Code Section** (`basic_backend.cc:107-116`):
```cpp
if (is_unified_compile) {
  exe_network_ = OVCore::Get()->CompileModel(model, ...);
} else {
  ov_model = CreateOVModel(std::move(model), ...);
  // 👆 AFFINITY SETTING WOULD GO HERE 👆
  exe_network_ = OVCore::Get()->CompileModel(ov_model, ...);
}
```

---

## Design Options Summary

### Option 1: ONNX Node Name Based API
- **API**: `affinity_by_name: {"/model/gqa/node": "CPU"}`
- **Effort**: HIGH (needs ONNX→OV mapping)
- **Use Case**: Fine-grained control

### Option 2: Operation Type Based API ⭐ **RECOMMENDED**
- **API**: `affinity_by_type: {"GroupQueryAttention": "CPU"}`
- **Effort**: MEDIUM
- **Use Case**: Covers 90% of cases (including Phi Silica)

### Option 3: Callback API
- **API**: `affinity_callback: function(op_info) -> device`
- **Effort**: MEDIUM-HIGH
- **Use Case**: Maximum flexibility

### Option 4: Hybrid Approach
- **API**: Both type-based + name-based
- **Effort**: MEDIUM-HIGH
- **Use Case**: Best of both worlds

---

## Implementation Plan

### Phase 1: Type-Based API (MVP)
**Timeline**: 2-3 weeks
**Goal**: Enable `affinity_by_type` provider option

1. Update `ProviderInfo` struct with `affinity_by_type` map
2. Parse provider option in `openvino_provider_factory.cc`
3. Apply affinity in `basic_backend.cc` before `CompileModel()`
4. Add validation (ensure ALL ops have affinity)
5. Test with PSU0/Phi Silica models

### Phase 2: Name-Based API (Enhancement)
**Timeline**: 3-4 weeks
**Goal**: Add `affinity_by_name` with pattern matching

1. Track ONNX→OV name mapping during conversion
2. Add wildcard/regex support
3. Update documentation

---

## Reporting Results to JIRA

After running both scripts, report:

```
## HETERO Affinity POC Results

**Feasibility**: [FEASIBLE / BLOCKED / NEEDS INVESTIGATION]

**Part 1 (OVEP Auto HETERO)**: [Scenario X]
- NPU Only: [PASS/FAIL]
- HETERO:NPU,CPU: [PASS/FAIL]
- CPU Only: [PASS/FAIL]

**Part 2 (OV Manual Affinity)**:
- Node Mapping Complexity: [LOW/MEDIUM/HIGH]
- Manual Affinity: [SUCCESS/FAILED]
- GQA CPU Support: [YES/NO]

**Key Findings**:
[Copy from script output]

**Design Recommendation**:
Option 2: Type-based API (covers 90% of use cases)

**Dependencies/Blockers**:
[e.g., GQA CPU support needed]

**Next Steps**:
1. [Based on scenario]
2. [Timeline]
```

---

## Questions for Your Team

Before implementation, clarify:

1. **Default Affinity**: If user sets affinity for some ops, what default for others?
   - Option A: Use automatic query result ⭐ (recommended)
   - Option B: Use first device in HETERO list
   - Option C: Fail if not all ops specified (strict)

2. **GQA CPU Support**: When will OpenVINO support GQA on CPU?
   - Coordinate with OpenVINO team
   - Track Sean's Phi model benchmarking work

3. **Multi-Subgraph**: How does affinity work with OVEP's graph splitting?
   - Each subgraph compiled separately
   - Affinity applies per-subgraph

---

## Useful Commands

```bash
# Visualize HETERO affinity (if .dot files generated)
dot -Tpng hetero_affinity.dot -o hetero_affinity.png

# Check OpenVINO version
python -c "import openvino; print(openvino.__version__)"

# Check available devices
python -c "import openvino as ov; print(ov.Core().available_devices)"

# Enable OpenVINO debug logs
export OPENVINO_LOG_LEVEL=DEBUG
```

---

## References

- **OpenVINO HETERO Docs**: https://docs.openvino.ai/2025/openvino-workflow/running-inference/inference-devices-and-modes/hetero-execution.html
- **OVEP Source**: `onnxruntime/core/providers/openvino/`
- **JIRA Parent**: CVS-173058
- **Preetha's Analysis**: Comment Sept 25, 2025
- **Mayuresh's Request**: Comment Oct 30, 2025

---

## Contact

- **POC Owner**: Jaswanth Gannamaneni
- **Branch**: `claude/ovep-hetero-affinity-poc-design-011CUchAdTjG5sSiXPxG59pE`

---

**Status**: Ready for execution on work PC with PSU0 model 🎯
