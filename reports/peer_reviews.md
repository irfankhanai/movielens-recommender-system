# Peer review

## Group 10

**Methodological soundness: 5**; very solid solution, with MF-ALS first tuned over 27 configurations on validation NDCG@10 and then MMR applied to the top 100 recommendations of the model, with a sanity check (lambda = 1 gave the same results as just the model).  
**Depth of analysis: 4**; the setup is clearly explained and the most important results and conclusions are highlighted, however it felt like a greater variety of results could have been shown.  
**Solution quality: 5**; the base model and every MMR component are specified clearly, and lambda = 1 reproducing the original MF-ALS top 10 including movie order confirms the re-ranker works correctly.  
**Communication: 5**; well-made slides and very good presentation speeches ensured that we as the audience understood their Part 3 project well, which is especially commendable since MF-ALS seems to be one of the lesser-known models.  

**Biggest strength:** compared to most groups, using MF-ALS with MMR was quite unique, which made the presentation stand out, further helped by the high quality of the solution.  
**Biggest weakness:** we would have preferred more results and conclusions on the slides themselves for an even more in-depth look.

## Group 17

**Methodological soundness: 5**; the protocol is sound, with a global temporal split, tuning only on validation, ranking over the full unseen catalogue and a fixed set of evaluation users, as well as using confidence intervals for conclusions instead of raw metric differences.  
**Depth of analysis: 5**; very well-made analysis, which covered not only the core accuracy-diversity trade-off but also other metrics in depth, and included an interesting look into a number they could not yet explain.  
**Solution quality: 5**; the base model, every MMR component and all metrics are specified clearly and in detail.  
**Communication: 4**; very solid slides and presentation, however due to time constraints not all of the slides could be presented.  

**Biggest strength:** high quality analysis of results, giving well-supported conclusions such as mild MMR adding genre diversity with no measurable accuracy loss.  
**Biggest weakness:** too much to present in a limited time slot, which forced them to skip some parts.

## Group 21

**Methodological soundness: 5**; very solid solution, with MMR applied to the top 100 results from Mult-VAE over a full lambda sweep, with a sanity check (lambda = 1 gave the same results as just the model in Part 2).  
**Depth of analysis: 5**; the analysis goes well beyond NDCG, covering the full accuracy-diversity frontier, coverage, Gini and calibration, and which user groups pay the accuracy cost.  
**Solution quality: 5**; the base model, MMR formula, genre feature space and candidate set are all clearly specified, and the implementation was checked against an independent version on 30 random cases × 5 lambda values.  
**Communication: 4**; very well-made slides and a good presentation, however the delivery felt a little underprepared.  

**Biggest strength:** great interpretation and analysis of the data, turning the lambda sweep into clear findings such as diversity being almost free down to lambda = 0.7.  
**Biggest weakness:** the delivery seemed a little underprepared, which took away from otherwise strong slides and findings.