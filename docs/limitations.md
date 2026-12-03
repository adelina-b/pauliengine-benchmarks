# Interpretation of the comparison

The benchmarks compare the reported interfaces on the specified input distributions and hardware. Several packages require explicit sum handling, simplification, operand clones, or a one-term sum for a single Pauli string. These operations remain within the timed wrapper where specified in the adapter tables. Julia, Python, C++, and Rust also have different result-disposal semantics.

Dense inputs are sampled uniformly from `I`, `X`, `Y`, and `Z` at each site. Weight-four supports are sampled uniformly without replacement. Other support distributions may give different overlap counts, output sizes, and runtime scaling. The sparse dispatch threshold depends on the actual support span and mean weight.

The uncertainty describes variability across ten input means. It does not bound measurement variation caused by shared-node activity, different NUMA placement, or different builds. The measurements retain their actual source revision; they do not represent a controlled before-and-after software comparison across different allocations. Neither a reference slope nor a finite-range runtime curve establishes an asymptotic bound.

Full independent coefficient checks cover the small and selected larger tests. Large workloads also use selected-coefficient checks or rely on validated kernels. Timing points with missing measurements retain their status. No unmeasured runtime or speedup is inferred. Runtime factors below one indicate that the corresponding comparator is faster for that workload.
