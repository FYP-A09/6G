# Bibliography verification report

Generated 2026-12-08. Original files were not modified; corrected copies are `technical/references.verified.bib` and `survey/references.verified.bib`. All citation keys are unchanged. Both verified files were compiled with BibTeX + IEEEtran.bst (`\nocite{*}`): 43 and 80 entries, no warnings or errors.

**Status definitions.** *verified*: every existing field matched the authoritative record; missing data may have been added (DOI, pages, volume, the full author list in place of "and others"). *corrected*: at least one existing value was wrong (author name, title, DOI, year, spurious "others"), required data was missing (empty or surname-only author list), or the entry was moved from an arXiv preprint to its now-published version. *unverified*: the work could not be found or the details looked fabricated.

## Unverified entries

None. Every entry in both files was found on Crossref, a publisher or proceedings page, arXiv, OpenReview, or the ITU site.

## Items to review

- `samarakoon2022`: the first author was listed as "Himaja Samarakoon"; the arXiv record gives **Sehan** Samarakoon. The arXiv paper has no peer-reviewed version under the same title. A related peer-reviewed descriptor exists: Siriwardhana et al., "Descriptor: 5G Wireless Network Intrusion Detection Dataset (5G-NIDD)", IEEE Data Descriptions, vol. 2, 2025, doi:10.1109/IEEEDATA.2025.3592888. It is noted in a comment but not substituted, because the title and author order differ. You may prefer to cite it.
- `bonati2023openrangym`: the old comment gave arXiv:2202.10318, which is a different, earlier OpenRAN Gym paper with a different title. The bib entry itself (Computer Networks, vol. 220, 2023) is correct.
- `ali2025`, `ndt6g2025`, `dtn6g2026`, `alam2025oranslicing`, `dtaas2025`: these now cite the published version, not the arXiv preprint. `ali2025` and `alam2025oranslicing` now have year 2026 (issue year), and `dtn6g2026` has a different title. Check that the in-text descriptions still match.
- `peerj2026marl`: the published title begins "A Review of ...". If the survey text quotes the old title, update it.
- `hamilton2017`, `lowe2017`, `ke2017lightgbm`: the NeurIPS 2017 proceedings pages give no page numbers, so none were added.
- `seo2018gconvgru`: the Crossref record does not give the LNCS volume number, so it was left out rather than guessed.

## technical/references.bib (43 entries: 37 verified, 6 corrected, 0 unverified)

| key | status | what changed | source |
|---|---|---|---|
| `barlacchi2015` | verified | Expanded "and others" to all 10 authors. | https://doi.org/10.1038/sdata.2015.55 |
| `samarakoon2022` | corrected | First author given name was wrong ("Himaja" -> "Sehan"); expanded to all 8 authors; title capitalisation per arXiv; arXiv id moved to eprint/archivePrefix. Related peer-reviewed descriptor noted in a comment (not substituted: different title and author order). | https://arxiv.org/abs/2212.01298 |
| `bega2020deepcog` | corrected | DOI was wrong (10.1109/JSAC.2019.2959261 does not resolve) -> 10.1109/JSAC.2019.2959245. | https://doi.org/10.1109/JSAC.2019.2959245 |
| `hamilton2017` | verified | No change. | https://papers.nips.cc/paper_files/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html |
| `lowe2017` | verified | No change. | https://papers.nips.cc/paper_files/paper/2017/hash/68a9750337a418a86fe06c1991a1d64c-Abstract.html |
| `yang2018` | verified | No change. | https://proceedings.mlr.press/v80/yang18d.html |
| `kim2022revin` | corrected | Two author given names were wrong: "Kim, Jinwoo" -> "Kim, Jinhee"; "Park, Cheonhui" -> "Park, Cheonbok". | https://openreview.net/forum?id=cGDAkQo1C0p |
| `nardini2020` | corrected | Three author given names were wrong: "Gianluca" -> "Giovanni" Nardini, "Pankaj" -> "Purvi" Thakkar, "Antonino" -> "Antonio" Virdis; title punctuation per publisher ("Simu5G--An OMNeT++ Library ..."). | https://doi.org/10.1109/ACCESS.2020.3028550 |
| `agarwal2021` | verified | Added pages 29304--29320. | https://papers.nips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html |
| `gorsane2022` | verified | Added volume 35, pages 5510--5521, DOI. | https://doi.org/10.52202/068431-0398 |
| `henderson2018` | verified | Added volume 32, number 1, DOI. | https://doi.org/10.1609/aaai.v32i1.11694 |
| `nativendt2025` | verified | Expanded "and others" to all 9 authors. | https://doi.org/10.1109/MCOM.001.2400216 |
| `attentionvirt2025` | verified | No change. | https://doi.org/10.1109/MNET.2025.3552137 |
| `dte2e2023` | verified | No change (published 2024; key says 2023, left as is). | https://doi.org/10.1109/MIC.2023.3332252 |
| `ali2025` | corrected | arXiv preprint now published: @misc -> @article in IEEE Wireless Commun. Lett., vol. 15, pp. 66--70, 2026, with DOI; year 2025 -> 2026; "Huseyin" -> "H\"useyin". | https://doi.org/10.1109/LWC.2025.3618622 |
| `selfopt2026` | verified | No change. | https://doi.org/10.1109/LNET.2026.3664288 |
| `holtwinters2020` | corrected | Removed spurious "and others" (paper has exactly 3 authors); added volume 8 and pages 133700--133712. | https://doi.org/10.1109/ACCESS.2020.3010623 |
| `li2026` | verified | Replaced "and others" with the fifth author (Wang, Chao); added volume 25, number 5, pages 7258--7273. | https://doi.org/10.1109/TMC.2025.3642213 |
| `imaddpg2023` | verified | No change. | https://doi.org/10.1109/TVT.2023.3268671 |
| `schulman2017ppo` | verified | arXiv id moved to eprint/archivePrefix (howpublished kept). | https://arxiv.org/abs/1707.06347 |
| `yu2022mappo` | verified | Added volume 35, pages 24611--24624, DOI. | https://doi.org/10.52202/068431-1787 |
| `dewitt2020ippo` | verified | arXiv id moved to eprint/archivePrefix. No peer-reviewed version found. | https://arxiv.org/abs/2011.09533 |
| `schulman2016gae` | verified | No change (ICLR 2016 confirmed on the ICLR 2016 accepted-papers list); added arXiv eprint. | https://arxiv.org/abs/1506.02438 |
| `bahri2022scarf` | verified | No change. | https://openreview.net/forum?id=CuV_qYkmKb3 |
| `rubachev2022revisiting` | verified | arXiv id moved to eprint/archivePrefix. No peer-reviewed version found. | https://arxiv.org/abs/2207.03208 |
| `foukas2017` | verified | Added DOI. | https://doi.org/10.1109/MCOM.2017.1600951 |
| `afolabi2018` | verified | Added DOI. | https://doi.org/10.1109/COMST.2018.2815638 |
| `popovski2018` | verified | Added DOI. | https://doi.org/10.1109/ACCESS.2018.2872781 |
| `almasan2022` | verified | Expanded "and others" to all 16 authors; added DOI. | https://doi.org/10.1109/MCOM.001.2200012 |
| `itu3090` | verified | Added edition date (02/2022) to howpublished. | https://www.itu.int/rec/T-REC-Y.3090 |
| `hu2022icc` | verified | Added pages 3202--3207 and DOI. | https://doi.org/10.1109/ICC45855.2022.9838518 |
| `hu2023ojcoms` | verified | No change. | https://doi.org/10.1109/OJCOMS.2023.3273310 |
| `wu2021ton` | verified | Added DOI. | https://doi.org/10.1109/TNET.2021.3053771 |
| `nagib2023` | verified | Added pages 2644--2649 and DOI. | https://doi.org/10.1109/GLOBECOM54140.2023.10437780 |
| `papoudakis2021` | verified | Added volume 1. | https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/a8baa56554f96369ab93e4f3bb068c22-Abstract-round1.html |
| `christianos2021` | verified | Added pages 1989--1998. | https://proceedings.mlr.press/v139/christianos21a.html |
| `zhang2018mobihoc` | verified | Added DOI. | https://doi.org/10.1145/3209582.3209606 |
| `jiang2022traffic` | verified | No change. | https://doi.org/10.1016/j.eswa.2022.117163 |
| `li2018dcrnn` | verified | No change. | https://openreview.net/forum?id=SJiHXGWAZ |
| `yu2018stgcn` | verified | Added DOI. | https://doi.org/10.24963/ijcai.2018/505 |
| `wu2019gwnet` | verified | Added DOI. | https://doi.org/10.24963/ijcai.2019/264 |
| `cho2014` | verified | Added DOI. | https://doi.org/10.3115/v1/D14-1179 |
| `polese2023oran` | verified | Added DOI. | https://doi.org/10.1109/COMST.2023.3239220 |

## survey/references.bib (80 entries: 65 verified, 15 corrected, 0 unverified)

| key | status | what changed | source |
|---|---|---|---|
| `afolabi2018` | verified | Added DOI. | https://doi.org/10.1109/COMST.2018.2815638 |
| `agarwal2021` | verified | Added pages 29304--29320. | https://papers.nips.cc/paper_files/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html |
| `ali2025` | corrected | arXiv preprint now published: @misc -> @article in IEEE Wireless Commun. Lett., vol. 15, pp. 66--70, 2026, with DOI; year 2025 -> 2026; "Huseyin" -> "H\"useyin". | https://doi.org/10.1109/LWC.2025.3618622 |
| `almasan2022` | verified | Expanded "and others" to all 16 authors; added DOI. | https://doi.org/10.1109/MCOM.001.2200012 |
| `attentionvirt2025` | verified | No change. | https://doi.org/10.1109/MNET.2025.3552137 |
| `bahri2022scarf` | verified | No change. | https://openreview.net/forum?id=CuV_qYkmKb3 |
| `barlacchi2015` | verified | Expanded "and others" to all 10 authors. | https://doi.org/10.1038/sdata.2015.55 |
| `bega2020deepcog` | corrected | DOI was wrong (10.1109/JSAC.2019.2959261 does not resolve) -> 10.1109/JSAC.2019.2959245. | https://doi.org/10.1109/JSAC.2019.2959245 |
| `christianos2021` | verified | Added pages 1989--1998. | https://proceedings.mlr.press/v139/christianos21a.html |
| `dewitt2020ippo` | verified | arXiv id moved to eprint/archivePrefix. No peer-reviewed version found. | https://arxiv.org/abs/2011.09533 |
| `dte2e2023` | verified | No change (published 2024; key says 2023, left as is). | https://doi.org/10.1109/MIC.2023.3332252 |
| `foukas2017` | verified | Added DOI. | https://doi.org/10.1109/MCOM.2017.1600951 |
| `gorsane2022` | verified | Added volume 35, pages 5510--5521, DOI. | https://doi.org/10.52202/068431-0398 |
| `hamilton2017` | verified | No change. | https://papers.nips.cc/paper_files/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html |
| `henderson2018` | verified | Added volume 32, number 1, DOI. | https://doi.org/10.1609/aaai.v32i1.11694 |
| `holtwinters2020` | corrected | Removed spurious "and others" (paper has exactly 3 authors); added volume 8 and pages 133700--133712. | https://doi.org/10.1109/ACCESS.2020.3010623 |
| `hu2022icc` | verified | Added pages 3202--3207 and DOI. | https://doi.org/10.1109/ICC45855.2022.9838518 |
| `hu2023ojcoms` | verified | No change. | https://doi.org/10.1109/OJCOMS.2023.3273310 |
| `imaddpg2023` | verified | No change. | https://doi.org/10.1109/TVT.2023.3268671 |
| `itu3090` | verified | Added edition date (02/2022) to howpublished. | https://www.itu.int/rec/T-REC-Y.3090 |
| `jiang2022traffic` | verified | No change. | https://doi.org/10.1016/j.eswa.2022.117163 |
| `kim2022revin` | corrected | Two author given names were wrong: "Kim, Jinwoo" -> "Kim, Jinhee"; "Park, Cheonhui" -> "Park, Cheonbok". | https://openreview.net/forum?id=cGDAkQo1C0p |
| `li2018dcrnn` | verified | No change. | https://openreview.net/forum?id=SJiHXGWAZ |
| `li2026` | verified | Replaced "and others" with the fifth author (Wang, Chao); added volume 25, number 5, pages 7258--7273. | https://doi.org/10.1109/TMC.2025.3642213 |
| `lowe2017` | verified | No change. | https://papers.nips.cc/paper_files/paper/2017/hash/68a9750337a418a86fe06c1991a1d64c-Abstract.html |
| `nagib2023` | verified | Added pages 2644--2649 and DOI. | https://doi.org/10.1109/GLOBECOM54140.2023.10437780 |
| `nardini2020` | corrected | Three author given names were wrong: "Gianluca" -> "Giovanni" Nardini, "Pankaj" -> "Purvi" Thakkar, "Antonino" -> "Antonio" Virdis; title punctuation per publisher ("Simu5G--An OMNeT++ Library ..."). | https://doi.org/10.1109/ACCESS.2020.3028550 |
| `nativendt2025` | verified | Expanded "and others" to all 9 authors. | https://doi.org/10.1109/MCOM.001.2400216 |
| `papoudakis2021` | verified | Added volume 1. | https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/a8baa56554f96369ab93e4f3bb068c22-Abstract-round1.html |
| `polese2023oran` | verified | Added DOI. | https://doi.org/10.1109/COMST.2023.3239220 |
| `popovski2018` | verified | Added DOI. | https://doi.org/10.1109/ACCESS.2018.2872781 |
| `rubachev2022revisiting` | verified | arXiv id moved to eprint/archivePrefix. No peer-reviewed version found. | https://arxiv.org/abs/2207.03208 |
| `samarakoon2022` | corrected | First author given name was wrong ("Himaja" -> "Sehan"); expanded to all 8 authors; title capitalisation per arXiv; arXiv id moved to eprint/archivePrefix. Related peer-reviewed descriptor noted in a comment (not substituted: different title and author order). | https://arxiv.org/abs/2212.01298 |
| `selfopt2026` | verified | No change. | https://doi.org/10.1109/LNET.2026.3664288 |
| `wu2019gwnet` | verified | Added DOI. | https://doi.org/10.24963/ijcai.2019/264 |
| `wu2021ton` | verified | Added DOI. | https://doi.org/10.1109/TNET.2021.3053771 |
| `yang2018` | verified | No change. | https://proceedings.mlr.press/v80/yang18d.html |
| `yu2018stgcn` | verified | Added DOI. | https://doi.org/10.24963/ijcai.2018/505 |
| `yu2022mappo` | verified | Added volume 35, pages 24611--24624, DOI. | https://doi.org/10.52202/068431-1787 |
| `zhang2018mobihoc` | verified | Added DOI. | https://doi.org/10.1145/3209582.3209606 |
| `page2021` | verified | No change (26 authors; first 10 + "others" kept). | https://doi.org/10.1136/bmj.n71 |
| `slicingforai2025` | verified | Expanded author initials to full given names. | https://doi.org/10.1109/TNSM.2025.3603391 |
| `drle2e2023` | verified | No change. | https://doi.org/10.1109/MNET.113.2100739 |
| `slicemobility2022` | verified | No change. | https://doi.org/10.1109/TWC.2022.3182591 |
| `ke2017lightgbm` | verified | Added volume 30. | https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html |
| `yoon2020vime` | verified | Added volume 33, pages 11033--11043. | https://papers.nips.cc/paper_files/paper/2020/hash/7d97667a3e056acab9aaf653807b4a03-Abstract.html |
| `chowdhury2025` | verified | Added howpublished for IEEEtran. No peer-reviewed version found (also posted on TechRxiv). | https://arxiv.org/abs/2510.10756 |
| `eslami2025sslcl` | verified | No change. | https://doi.org/10.1109/OJCOMS.2025.3625534 |
| `ndt6g2025` | corrected | Authors were missing: added all 15 authors. arXiv preprint now published: @misc -> @article in IEEE Open J. Commun. Soc., vol. 6, pp. 6866--6911, 2025, with DOI. | https://doi.org/10.1109/OJCOMS.2025.3599866 |
| `dtn6g2026` | corrected | Title was wrong ("Intelligent Control" -> "AI-Driven Control"); author list had surnames only and omitted Vouyioukas (3rd of 4 authors); arXiv preprint now published: @misc -> @article in Sensors, vol. 26, no. 23, art. 7462, 2026, with DOI. | https://doi.org/10.3390/s26237462 |
| `masaracchia2022` | verified | Expanded "and others" to all 5 authors; added DOI. | https://doi.org/10.1109/OJCOMS.2022.3219015 |
| `gnndt2023` | corrected | Authors were missing: added all 5 authors from the publisher record. | https://doi.org/10.3390/fi15120377 |
| `jiang2022gnn` | verified | Added volume 185, pages 40--54, DOI. | https://doi.org/10.1016/j.comcom.2021.12.015 |
| `mehrnia2026kpi` | corrected | Author list had surnames only; added given names for all 7 authors; arXiv id moved to eprint/archivePrefix. No peer-reviewed version found. | https://arxiv.org/abs/2606.01972 |
| `peerj2026marl` | corrected | Authors were missing: added all 6 authors. Title was wrong (published title starts "A Review of ..."); added volume 12, article e3728 (pages), DOI; removed "Article cs-3728" note. | https://doi.org/10.7717/peerj-cs.3728 |
| `lu2026airan` | corrected | Author list had surnames only; added given names for all 5 authors; arXiv id moved to eprint/archivePrefix. No peer-reviewed version found. | https://arxiv.org/abs/2608.14877 |
| `yang2025sslwireless` | verified | Expanded "and others" to all 9 authors; added DOI. | https://doi.org/10.1109/MWC.002.2400197 |
| `khan2026wfm` | verified | Expanded initials to full given names; arXiv id moved to eprint/archivePrefix. No peer-reviewed version found. | https://arxiv.org/abs/2608.14694 |
| `zhang2026fmpc` | verified | Expanded initials to full given names; added volume 28, pages 4359--4393. | https://doi.org/10.1109/COMST.2025.3648785 |
| `alam2025oranslicing` | corrected | Published version exists: @misc (arXiv) -> @article in IEEE Commun. Surveys Tuts., vol. 28, pp. 1637--1678; year 2025 -> 2026 (issue year); expanded to all 11 authors; added DOI. | https://doi.org/10.1109/COMST.2025.3598406 |
| `dtaas2025` | corrected | Authors were missing: added both authors. arXiv preprint now published: @misc -> @inproceedings at ComManTel 2025, pp. 113--118, with DOI. | https://doi.org/10.1109/ComManTel68363.2025.11368601 |
| `farreras2024b5g` | corrected | Title was not the record's title ("B5G Network Slicing Dataset" -> Zenodo title); expanded "and others" to all 4 authors; added dataset DOI 10.5281/zenodo.10610616; Data in Brief article (vol. 55, 110738) kept in note. | https://doi.org/10.5281/zenodo.10610616 |
| `botez2025` | verified | No change. | https://doi.org/10.3390/electronics14020368 |
| `polese2023coloran` | verified | Added volume 22, number 10, pages 5787--5800, DOI. | https://doi.org/10.1109/TMC.2022.3188013 |
| `bonati2023openrangym` | verified | Added volume 220, article 109502 (pages), DOI. The arXiv id in the old comment (2202.10318) is a different, earlier OpenRAN Gym paper with a different title. | https://doi.org/10.1016/j.comnet.2022.109502 |
| `patriciello2019lena` | verified | Added DOI. | https://doi.org/10.1016/j.simpat.2019.101933 |
| `rusek2020routenet` | verified | Added DOI. | https://doi.org/10.1109/JSAC.2020.3000405 |
| `he2022mae` | verified | Added pages 15979--15988 (IEEE Xplore pagination) and DOI. | https://doi.org/10.1109/CVPR52688.2022.01553 |
| `chen2020simclr` | verified | Added series PMLR, volume 119, pages 1597--1607. | https://proceedings.mlr.press/v119/chen20j.html |
| `velickovic2019dgi` | verified | No change. | https://openreview.net/forum?id=rklz9iAcKQ |
| `you2020graphcl` | verified | Added volume 33, pages 5812--5823. | https://papers.nips.cc/paper_files/paper/2020/hash/3fe230348e9a12c13120749e3f9fa4cd-Abstract.html |
| `arp2022dos` | verified | Expanded "and others" to all 8 authors; added pages 3971--3988; booktitle now names the 31st symposium. | https://www.usenix.org/conference/usenixsecurity22/presentation/arp |
| `seo2018gconvgru` | verified | Added series (LNCS), publisher, pages 362--373, DOI. | https://doi.org/10.1007/978-3-030-04167-0_33 |
| `pareja2020evolvegcn` | verified | Expanded "and others" to all 9 authors; added volume 34, number 4, pages 5363--5370, DOI. | https://doi.org/10.1609/aaai.v34i04.5984 |
| `rossi2020tgn` | verified | arXiv id moved to eprint/archivePrefix. No archival peer-reviewed version found. | https://arxiv.org/abs/2006.10637 |
| `liu2021onslicing` | verified | Added pages 141--153 and DOI. | https://doi.org/10.1145/3485983.3494850 |
| `sunehag2018vdn` | verified | Expanded "and others" to all 11 authors; added pages 2085--2087 and DOI (resolves to ACM DL). | https://doi.org/10.65109/jsrc7365 |
| `rashid2018qmix` | verified | Added series PMLR, volume 80, pages 4295--4304. | https://proceedings.mlr.press/v80/rashid18a.html |
| `gebru2021datasheets` | verified | Expanded "and others" to all 7 authors; added DOI. | https://doi.org/10.1145/3458723 |
| `pineau2021reproducibility` | verified | Expanded "and others" to all 8 authors; added number 164, pages 1--20. | https://jmlr.org/papers/v22/20-303.html |
