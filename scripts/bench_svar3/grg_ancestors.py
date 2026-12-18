# /// script
# requires-python = ">=3.10"
# dependencies = ["pygrgl", "numpy"]
# ///
"""How many GRG nodes one haplotype read walks (spec 2026-12-17-svar3-hapdict).

A haplotype carries a mutation iff the mutation's node is an ancestor of the
haplotype's sample node, so reading one haplotype means collecting all of its
ancestors. Build the GRG first, then run this with uv:

    uv run --with pygrgl -- grg construct -j 16 --out-file x.grg in.vcf.gz
    uv run scripts/bench_svar3/grg_ancestors.py x.grg
"""

import random
import sys

import numpy as np
import pygrgl


def main() -> None:
    g = pygrgl.load_immutable_grg(sys.argv[1], load_up_edges=True)
    print(f"samples {g.num_samples} nodes {g.num_nodes} mutations {g.num_mutations}")
    rng = random.Random(0)
    sizes = []
    for s in rng.sample(range(g.num_samples), min(64, g.num_samples)):
        seen, stack = {s}, [s]
        while stack:
            for p in g.get_up_edges(stack.pop()):
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        sizes.append(len(seen))
    print(
        f"ancestors per hap: mean {np.mean(sizes):.0f} median {np.median(sizes):.0f}"
        f" max {max(sizes)} ({np.mean(sizes) / g.num_nodes:.3f} of the graph)"
    )


if __name__ == "__main__":
    main()
