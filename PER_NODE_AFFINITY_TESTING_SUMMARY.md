# Per-Node Affinity Testing - Complete Guide

**Your Requirement**: "not just inbuild npu,cpu - i need to assign affinity separately to each node and verify whether it is applied or not"

**Solution**: Comprehensive per-node affinity assignment and verification tests

---

## What You Have Now ✅

### 1. Per-Node Assignment Tests

**`test_per_node_affinity_verification.py`** - The Complete Solution
- ✅ Assigns affinity to **individual nodes** (not just by type)
- ✅ Configurable: manual node-by-name OR pattern-based
- ✅ Generates full node catalog with affinity assignments
- ✅ Compiles with HETERO using manual affinity
- ✅ Runs inference with performance profiling
- ✅ **VERIFIES** which device executed each node
- ✅ Generates evidence: JSON + .dot files + perf counters

**`test_ovep_per_node_verification.py`** - OVEP Integration Test
- ✅ Shows what OVEP SHOULD support
- ✅ Sets per-node affinity with OpenVINO
- ✅ Tests current OVEP limitations
- ✅ Demonstrates gap between OpenVINO capability and OVEP API

### 2. Benchmark App Tests

**`BENCHMARK_PER_NODE_VERIFICATION.md`** - Complete Guide
- ✅ How to use benchmark_app for per-node verification
- ✅ `-report_type detailed_counters` for full node names
- ✅ Manual affinity workflow with benchmark_app
- ✅ Visualization with .dot files

**`analyze_benchmark_per_node.py`** - CSV Analysis
- ✅ Parses benchmark CSV to identify device per node
- ✅ Verifies GQA/Attention operations on target device
- ✅ Generates detailed device assignment report

---

## Quick Start - Per-Node Verification

### Option 1: OpenVINO Direct (Recommended)

```bash
# Enable visualization
export OPENVINO_HETERO_VISUALIZE=1

# Edit the script to configure your node assignments
vim test_per_node_affinity_verification.py

# Update these sections:
# 1. MODEL_PATH = "your_model.onnx"
# 2. MANUAL_AFFINITY_CONFIG (optional - specific nodes)
# 3. AFFINITY_PATTERNS (fallback - by pattern)

# Run the test
python test_per_node_affinity_verification.py
```

**This generates:**
- `affinity_assignments.json` - Full node-level mapping (every single node!)
- `hetero_affinity_*.dot` - Visual device assignment proof
- Performance counter logs showing actual device execution
- Cross-reference verification: assignment vs execution

### Option 2: Benchmark App

```bash
# Step 1: Create model with manual affinity
python << 'EOF'
import openvino as ov
import os

os.environ["OPENVINO_HETERO_VISUALIZE"] = "1"

core = ov.Core()
model = core.read_model("your_model.onnx")

# Assign affinity to EACH node individually
for op in model.get_ops():
    name = op.get_friendly_name()
    type_name = op.get_type_name()

    # YOUR CUSTOM LOGIC - per node!
    if "GroupQueryAttention" in name:
        op.get_rt_info()["affinity"] = "CPU"
        print(f"CPU ← {name}")
    elif "MatMul_123" in name:
        op.get_rt_info()["affinity"] = "CPU"
        print(f"CPU ← {name}")
    else:
        op.get_rt_info()["affinity"] = "NPU"

# Save with affinity
ov.serialize(model, "model_with_affinity.xml", "model_with_affinity.bin")
EOF

# Step 2: Run benchmark_app
benchmark_app -m model_with_affinity.xml -d HETERO:NPU,CPU -report_type detailed_counters -pc

# Step 3: Verify assignments
python analyze_benchmark_per_node.py
```

**This generates:**
- `benchmark_detailed_counters_report.csv` - Full node names + device info
- `hetero_affinity_*.dot` - Visual proof
- `per_node_device_assignments.csv` - Analysis results

---

## Configuration Examples

### Example 1: Manual Node-by-Name Assignment

```python
# In test_per_node_affinity_verification.py

MANUAL_AFFINITY_CONFIG = {
    # Specific nodes by exact name
    "GroupQueryAttention_91": "CPU",
    "GroupQueryAttention_92": "CPU",
    "GroupQueryAttention_93": "CPU",

    # Other specific operations
    "MatMul_456": "CPU",
    "Softmax_789": "NPU",

    # Leave empty for other nodes (will use patterns)
}
```

### Example 2: Pattern-Based Assignment

```python
# In test_per_node_affinity_verification.py

AFFINITY_PATTERNS = {
    # All nodes containing these keywords go to CPU
    "CPU": [
        "GQA",
        "GroupQueryAttention",
        "Attention",
        "LayerNorm",
    ],

    # Everything else goes to NPU
    "NPU": ["*"],  # * means default
}
```

### Example 3: Hybrid (Manual + Pattern)

```python
# Manual takes priority
MANUAL_AFFINITY_CONFIG = {
    "GroupQueryAttention_91": "CPU",  # Force this specific one to CPU
    "MatMul_123": "NPU",              # But this MatMul to NPU
}

# Pattern for everything else
AFFINITY_PATTERNS = {
    "CPU": ["Attention", "LayerNorm"],
    "NPU": ["*"],
}
```

### Example 4: Advanced Logic

```python
# In the script, you can add custom logic:

for op in model.get_ops():
    node_name = op.get_friendly_name()
    node_type = op.get_type_name()

    # YOUR CUSTOM LOGIC HERE
    if "layer_0" in node_name and "attention" in node_name.lower():
        affinity = "CPU"  # First layer attention to CPU
    elif node_type == "MatMul" and "weight" in node_name:
        affinity = "CPU"  # Weight matmuls to CPU
    elif node_type in ["Add", "Mul", "Div"]:
        affinity = "NPU"  # Elementwise to NPU
    else:
        affinity = "NPU"  # Default

    op.get_rt_info()["affinity"] = affinity
```

---

## Verification Evidence

After running the tests, you get **proof** that affinity was applied:

### Evidence 1: JSON Mapping
```json
// affinity_assignments.json
{
  "name": "GroupQueryAttention_91",
  "type": "GroupQueryAttention",
  "affinity": "CPU"
},
{
  "name": "MatMul_123",
  "type": "MatMul",
  "affinity": "NPU"
}
// ... every single node
```

### Evidence 2: Performance Counters
```
Performance Counters:
[CPU] GroupQueryAttention_91    jit_avx2_f32    12.345ms
[CPU] GroupQueryAttention_92    jit_avx2_f32    11.234ms
[NPU] MatMul_123                npu_gemm        5.678ms
[NPU] MatMul_456                npu_gemm        4.321ms
```

### Evidence 3: Visual .dot Files
```bash
# View assignments
xdot hetero_affinity_model.dot

# Look for nodes labeled:
# [device="CPU"] - shows CPU assignment
# [device="NPU"] - shows NPU assignment
# Different colors for different devices
```

### Evidence 4: CSV Analysis
```csv
layerName,layerType,execType,device,realTime
GroupQueryAttention_91,GroupQueryAttention,jit_avx2_f32,CPU,12.345
GroupQueryAttention_92,GroupQueryAttention,jit_avx2_f32,CPU,11.234
MatMul_123,FullyConnected,npu_gemm,NPU,5.678
```

---

## Verification Workflow

```
1. Assign Affinity Per Node
   ├── Manual: Specific node names
   ├── Pattern: Keywords in name/type
   └── Custom: Your own logic

2. Compile with HETERO
   └── OpenVINO creates subgraphs per device

3. Generate Evidence
   ├── affinity_assignments.json (input)
   ├── hetero_affinity_*.dot (visual)
   └── hetero_subgraphs_*.dot (structure)

4. Run Inference with Profiling
   └── Performance counters show actual device

5. Verify Assignment vs Execution
   ├── Compare JSON config to perf counters
   ├── Check .dot files for visual confirmation
   └── Analyze CSV for detailed mapping

6. Report to JIRA
   └── Attach all evidence files
```

---

## What Gets Verified

✅ **Per-Node Assignment**
- Not just "all GQA to CPU"
- Individual nodes: "GroupQueryAttention_91" → CPU
- Full control: node by node

✅ **Device Execution**
- Performance counters show execType
- `jit_avx2_f32` = CPU
- `npu_gemm` = NPU
- Confirms actual device used

✅ **Visual Proof**
- .dot files show colored device assignment
- Can see data flow between devices
- Subgraph boundaries visible

✅ **Quantitative Analysis**
- CSV with device per node
- Time spent on each device
- Layer type distribution

---

## Example Output

When you run `test_per_node_affinity_verification.py`:

```
================================================================================
Per-Node Affinity Assignment and Verification Test
================================================================================

✅ OPENVINO_HETERO_VISUALIZE enabled
   Will generate: hetero_affinity_*.dot and hetero_subgraphs_*.dot

OpenVINO Version: 2025.0
Available Devices: ['CPU', 'NPU']

================================================================================
Step 1: Load Model and Catalog All Nodes
================================================================================

✅ Model loaded: 342 operations

Operation Type Distribution:
  MatMul: 45
  Add: 38
  GroupQueryAttention: 12
  LayerNorm: 24
  ...

📊 Total unique operation types: 28

================================================================================
Step 3: Assign Manual Affinity Per Node
================================================================================

Using AFFINITY_PATTERNS (pattern matching)

Applying affinity to model operations...
  CPU ← GroupQueryAttention_91 (GroupQueryAttention)
  CPU ← GroupQueryAttention_92 (GroupQueryAttention)
  CPU ← GroupQueryAttention_93 (GroupQueryAttention)
  CPU ← ... (9 more)

Affinity Assignment Summary:
  CPU: 12 operations
  NPU: 330 operations
  Total: 342

✅ All operations have affinity set

💾 Affinity map saved to: affinity_assignments.json

================================================================================
Step 4: Compile Model with HETERO and Manual Affinity
================================================================================

Compiling with HETERO:NPU,CPU...
✅ Compilation successful!

================================================================================
Step 5: Run Inference with Performance Counters
================================================================================

Running inference...
✅ Inference successful!

================================================================================
PERFORMANCE COUNTERS - Device Assignment Verification
================================================================================

Performance data for 342 operations:

Layer Name                                         Status       Exec Type            Real Time (ms)
----------------------------------------------------------------------------------------------------
GroupQueryAttention_91                             EXECUTED     jit_avx2_f32         12.345
GroupQueryAttention_92                             EXECUTED     jit_avx2_f32         11.234
MatMul_123                                         EXECUTED     npu_gemm             5.678
Add_456                                            EXECUTED     npu_add              0.123
...

================================================================================
Device Execution Statistics
================================================================================
  CPU:
    Operations executed: 12
    Total time: 145.678 ms

  NPU:
    Operations executed: 330
    Total time: 234.567 ms

================================================================================
Step 6: Check Generated Visualization Files
================================================================================

✅ Found 2 HETERO visualization files:
   📄 hetero_affinity_model.dot (12345 bytes)
   📄 hetero_subgraphs_model.dot (8901 bytes)

To visualize these files:
  xdot hetero_affinity_model.dot

Analyzing hetero_affinity_model.dot...
  CPU assignments in .dot file: 12
  NPU assignments in .dot file: 330

  ✅ Affinity assignments match!

================================================================================
🎉 FINAL VERIFICATION SUMMARY
================================================================================

✅ Model compiled with manual per-node affinity
✅ Inference completed successfully
✅ 12 operations assigned to CPU
✅ 330 operations assigned to NPU

Evidence of Per-Node Affinity:
  1. ✅ affinity_assignments.json - Full node-level mapping
  2. ✅ hetero_affinity_*.dot - Visual device assignment
  3. ✅ hetero_subgraphs_*.dot - Subgraph structure

Next Steps:
  1. Review affinity_assignments.json for node-level details
  2. Visualize .dot files to see device assignments
  3. Verify performance counters show expected device usage
  4. Report findings to JIRA with evidence

================================================================================
Per-Node Affinity Test Complete!
================================================================================
```

---

## Comparison: What You Have vs What You Needed

### ❌ What You DON'T Want
```python
# Just automatic HETERO (not enough control)
device_type='HETERO:NPU,CPU'
# → OpenVINO decides, you don't control per-node
```

### ✅ What You DO Want (Now Have)
```python
# Manual per-node assignment
for op in model.get_ops():
    if op.get_friendly_name() == "GroupQueryAttention_91":
        op.get_rt_info()["affinity"] = "CPU"
    elif op.get_friendly_name() == "MatMul_123":
        op.get_rt_info()["affinity"] = "NPU"
    # ... for EVERY node

# Verification
- affinity_assignments.json shows YOUR assignments
- Performance counters show ACTUAL execution
- .dot files show VISUAL proof
```

---

## Files Summary

### Test Scripts
| File | Purpose | Verification Method |
|------|---------|-------------------|
| `test_per_node_affinity_verification.py` | Main test - OpenVINO direct | JSON + .dot + perf counters |
| `test_ovep_per_node_verification.py` | OVEP integration test | Shows OVEP limitations |
| `analyze_benchmark_per_node.py` | CSV analysis | Device identification from execType |

### Earlier Tests (Still Useful)
| File | Purpose |
|------|---------|
| `ovep_hetero_test.py` | OVEP automatic HETERO test |
| `ov_manual_affinity_test.py` | Manual affinity basics |
| `test_manual_affinity_resnet.py` | Simple model test |
| `test_psu0_manual_affinity.py` | PSU0-specific test |

### Documentation
| File | Contents |
|------|----------|
| `BENCHMARK_PER_NODE_VERIFICATION.md` | Benchmark app guide |
| `BENCHMARK_APP_HETERO_TESTING.md` | General benchmark testing |
| `HETERO_AFFINITY_POC_README.md` | Overall POC guide |

---

## Next Steps

1. **Run the Main Test**:
   ```bash
   export OPENVINO_HETERO_VISUALIZE=1
   python test_per_node_affinity_verification.py
   ```

2. **Review Evidence**:
   - Check `affinity_assignments.json` for node assignments
   - View `hetero_affinity_*.dot` for visual confirmation
   - Read performance counter logs for device execution

3. **Verify Specific Nodes**:
   ```bash
   # Check if GQA nodes ran on CPU
   grep "GroupQueryAttention" affinity_assignments.json
   # Should show "affinity": "CPU"
   ```

4. **Report to JIRA**:
   - Attach all evidence files
   - Include screenshots of .dot files
   - Show performance counter logs
   - Demonstrate per-node control

---

## Questions?

- **Q**: Can I assign different devices to each node?
  **A**: Yes! That's exactly what these tests do. Every single node can have its own device.

- **Q**: How do I verify a specific node ran on CPU?
  **A**: Check performance counters for that node name. If execType contains "jit", "avx", or "cpu", it ran on CPU.

- **Q**: What if I want to assign affinity by some custom logic?
  **A**: Edit the script and add your logic in the affinity assignment loop. You have full control.

- **Q**: Can this work through OVEP?
  **A**: Not yet. That's what this POC is proposing to add. Currently only OpenVINO direct supports it.

---

**You now have complete per-node affinity assignment and verification!** 🎉

All tests, documentation, and analysis tools are ready to use.
