First run (2026-11-04, patch at repo commit dc11ee3): only tensors in device buffers went to the GPU, and scratch memory was allocated and freed per tensor.
Tensors in host buffers (`token_embd`, all TQ2_0 tensors) stayed on the CPU decoder. Kept as the failed step behind section 30; `run_mutants.log` here ran on Q4_K_M at B = 256,
where no coded stream has a short last block, which is why the tail mutant survived.
