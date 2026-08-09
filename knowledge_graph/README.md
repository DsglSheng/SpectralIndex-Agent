# SI-KG data

`data/spectral_index_kg.json` is the released spectral-index knowledge graph used by SpectralIndex-Agent. It stores 273 index entities and their typed links to formulas, required bands, domains, compatible sensors, source citations, aliases, semantic context, and executable-tool associations.

The graph is derived from Awesome Spectral Indices (ASI) together with literature- and documentation-based semantic enrichment. This release provides the final runtime graph only; it does not include construction prompts, PDF-mining traces, intermediate source snapshots, or graph-building scripts. The upstream ASI catalogue and supporting code are available at [github.com/davemlz/espectro](https://github.com/davemlz/espectro).

ASI-derived material is used under the MIT License. Please cite Montero Loaiza et al. (2023), *Awesome Spectral Indices*, Scientific Data, https://doi.org/10.1038/s41597-023-02096-0, together with the SpectralIndex-Agent paper when using this data.
