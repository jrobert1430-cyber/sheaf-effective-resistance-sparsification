# Finite-Precision Spectral and Cohomological Barriers in Cellular Sheaf Sparsification

**Author:** Josh Roberts  
**Repository:** `https://github.com/jrobert1430-cyber/sheaf-effective-resistance-sparsification`

Analytic proofs, reproducible numerical verification suite, and standalone arXiv-ready LaTeX manuscript ([`paper/main.pdf`](paper/main.pdf)) for:

> **Finite-Precision Spectral and Cohomological Barriers in Cellular Sheaf Sparsification: Congruence-Wedin Bounds, Dense-Solver Walls, and Quantized Cycle-Holonomy Collapse**

## Summary of Results

Complementing Hansen–Ghrist (2019, Theorem 6.4) on effective-resistance cellular sheaf sparsification:

1. **Direct Constant-1 Relative Congruence-Wedin Bound & Factored Leverage Evaluation (Remark 2.1, Theorem 2.2):**
   - Computing block leverage scores directly from the thin SVD of the weighted coboundary $B = U\Sigma V^T$ ($\ell_e = \|U_e\|_F^2$, $\sum_e \ell_e = \operatorname{rank}(L_{\mathcal{F}})$) avoids squaring condition numbers into $L_{\mathcal{F}}^+$.
   - Whenever $\widetilde{L} = L_{\mathcal{F}}^{1/2}(I + \Delta)L_{\mathcal{F}}^{1/2}$ with $\|\Delta\|_2 < 1$, $\ker(\widetilde{L}) = H^0(\mathcal{F})$ identically and every separated bottom-$r$ nonzero invariant subspace obeys the $\kappa^+(L_{\mathcal{F}})$-free constant-1 bound $\|\sin\Theta(V_1, \widetilde{U}_1)\|_2 \le \|\Delta\|_2 / (\sqrt{1 - \|\Delta\|_2}\,\eta_{\mathrm{rel}}(\tilde{\lambda}_{k+r}, \lambda_{k+r+1}))$ (verified on `500/500` ill-conditioned PSD operators with $\kappa^+$ up to $1.5\times 10^{12}$).
2. **Two-Tier Floating-Point Solver Hierarchy (Table 1):**
   - Dense `binary64 eigh` on $\widetilde{L} = \widetilde{B}^T\widetilde{B}$ breaches the Congruence-Wedin bound by **$79.9\times$** ($d=1$) and **$107.1\times$** ($d=2$ $\mathrm{SO}(2)$ sheaf) at $\kappa^+ \sim 10^9$ via Fiedler leakage into $H^0(\mathcal{F})$.
   - Factored coboundary SVD (LAPACK `gesdd`) extends stability by 6–8 orders of magnitude, breaching the bound at $\kappa^+ \approx 3.2\times 10^{13}$ ($d=2$) before hitting its secondary $O(u\sqrt{\kappa^+})$ kernel drift.
3. **Quantized Cycle-Holonomy Collapse & Spanning-Tree Gauge Scope (Proposition 3.1, Theorem 3.2):**
   - Across `20/20` flat topology × bit-width cases ($b \in \{3, 4, 6, 8\}$, $\beta_1 \le 38$), entrywise quantization collapses $\dim H^0 \to 0$.
   - Spanning-tree gauge trivialization (storing $n_v$ full-precision vertex frames; spectrum-preserving for $\mathrm{O}(d)$ gauges, $\dim H^0$-preserving for $\mathrm{GL}(d)$ gauges) is sufficient to preserve $\dim H^0$ identically whenever all fundamental cycle holonomies lie on the grid, while failing in both directions on generic non-flat partial-$H^0$ tilted $\mathrm{SO}(3)$ sheaves ($1 \to 3$ or $1 \to 0$).

## Reproducibility

```bash
# Requires Python 3.10+, numpy
python3 verify/verify_sheaf_sparsification.py --read-only
```

Omit `--read-only` to regenerate `verify/verification_receipt.json`.

## License & Citation

Dual-licensed under `Apache-2.0` (code) and `CC-BY-4.0` (manuscript prose); see `LICENSE` and `CITATION.cff`.

## AI-Assistance and Reproducible Verification Disclosure

Portions of the numerical-algebraic exploration, verification scripting, and manuscript preparation were assisted by custom locally trained reasoning models and an automated verification harness developed by the author, alongside general-purpose large language model assistants (Gemini and Claude). All proofs in this paper are self-contained and analytically checkable by hand, and every random PSD stress test, dumbbell-sheaf benchmark, simple-graph sampling trial, and quantized holonomy check is independently reproduced by `verify/verify_sheaf_sparsification.py`; none of these models or tools are required to verify any result in the paper.
