# Chemical review of the explanations, normal vs residual (seed 42), 40 showcase molecules

Images: each panel pair is normal (left) and residual (right); a halo marks an atom whose importance is
at least 0.5 in the channel that is larger (red = positive channel, blue = negative channel).
Images 1 to 5 hold 8 molecules each (first image: 5649 5995 5365 487 6224 4129 4101 2492; the others in the
order of data/showcase_molecules.json without those). Judged by Claude from the images with general
solubility chemistry; for the residual model silence on size-explained hydrophobic bulk counts as correct.

Residual clearly more sensible (7): 8 (CO: normal red, residual blue), 274 (hexafluoropropene: normal marks
nothing), 3017 (isopropyl no longer red), 4535 (Cl-ring blue, COOH red), 7445 (whole nitronaphthalene blue),
4129 (azide no longer red), 2492 (only the OH carbon red, hydrocarbon bulk silent).
Normal clearly more sensible (7): 2473 (residual marks cyclohexyl carbons red), 3024 (triazine core red),
2083 (residual marks octyl CH2 next to Sn red), 4781 (residual marks the t-butyl red), 8619 (residual marks
the salicylic acid blue), 6759 (residual marks the benzene ring red), 4101 (residual marks two of three aryl
groups only).
Same, both sensible (20): 2888 5649 5995 4907 5365 7092 1010 8193 1323 487 6224 8414 1672 7726 7799 763 2127
4717 1915 6915. Same, both partly (4): 1201 8530 4877 23. Unclear (2): 7607 6391.
By size bin (heavy atoms 2-11 / 12-15 / 16-20 / 21-28), residual better vs normal better: 4:0 / 1:1 / 2:1 / 0:5.

## Size as graph-level input (seed 42): normal | residual | residual+concat | residual+offset
Images sizein_14_molecules_worse7.png and sizein_14_molecules_better7.png show, for the 7 molecules where the
residual model was judged worse than the normal one and the 7 where it was better, all four models.
By eye, concat vs residual: better on 4781 (t-butyl no longer red), 3024 (triazine silent), slightly 8619;
unchanged on 2473, 2083, 6759, 8, 274, 4535, 7445; worse on 3017 (isopropyl red again), 4129 (azide red again),
4101 (no atom marked at all); 2492 has the bulk marked blue next to the red OH (sensible chemistry, but not the
"only what deviates" criterion). The offset arm is practically identical to the residual model on all 14.
