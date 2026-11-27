# Earlier custom_refine (used for results/sweep_title.csv): same as the final one plus
# title-embedding prototypes. In the EM loop it added
#     Z += w_title * title_kappa * title @ unit(Q.T @ title).T
# where title = TITLE_EMB[idx] (encode_texts of 'a painting titled "<title>"'), optionally
# centred over the pool (title_center). Best Validation mean 66.54 (w_title 0.1, kappa 10,
# uncentred) vs 66.53 without it; centred versions dropped to 44-66. Removed from the method.
