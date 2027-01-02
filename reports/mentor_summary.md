1. **Goal:** Estimate tree DBH in centimetres from an RGB photo and its depth map.
2. **Data:** 378 GreenLens samples from five sites ([Zenodo record 10776713](https://zenodo.org/records/10776713)); RGB images, depth data, DBH, and condition labels.
3. **Split:** Grouped by site; 293 training-site samples support grouped CV, and all 85 Lu Xi samples were reserved for the single final test.
4. **Leakage:** No tree ID is supplied; grouping by site limits site leakage, but repeated trees across sites cannot be ruled out.
5. **Baseline:** Training-fold mean DBH baseline CV MAE was 30.411 cm, including sample 345.
6. **Selected candidate:** Model A v3 ratio median, chosen by the fixed CV-MAE rule; CV MAE 6.068 cm including sample 345 (5.989 cm without it).
7. **CV:** Model A v3 OOF MAE/RMSE/median AE were 6.068/11.197/2.991 cm; MAPE 32.863%, within 10% 48.464%, bias +2.267 cm, error SD 10.965 cm.
8. **Held-out test:** MAE/RMSE/median AE 4.253/8.140/2.189 cm; MAPE 26.161%, within 10% 44.706%, bias +2.717 cm, error SD 7.674 cm. Training-mean baseline MAE was 17.678 cm.
9. **Reliability/deployment/demo:** 74 test samples were reliable, 11 unreliable. On CPU (4 threads), SAM median/p95 was 16.70/20.28 s (10 images); feature/ratio used 50. Demo: gallery 0.11 s; sample 62 automatic 50.38 s (SAM 49.44); assisted click 0.47 s (cached embedding).
10. **Limitations/next:** Five sites, scarce large trees, no supplied tree ID or camera intrinsics, and imperfect masks; pursue broader independent-site validation and on-device timing when authorized.
