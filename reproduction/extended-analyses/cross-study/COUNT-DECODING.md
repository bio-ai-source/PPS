# Parse Evercode count decoding for GSE292219

The 10x multiome archive (GSE288579) stores raw integer RNA counts directly. The Parse Evercode H5AD files (GSE292219) store library-normalized, log-transformed expression scaled by per-gene standard deviations with upper capping at 10.

To recover exact integer transcript counts for the 32-gene clock and hepatocyte marker panel, we invert the per-gene scaling and log transformation using the deposited standard deviations, infer each cell's single-transcript increment from its smallest positive uncapped entry (requiring numerical rounding error $\le 0.025$ molecules), and normalize libraries using recorded transcript totals. Barcodes containing any capped panel entry or ambiguous reconstruction are excluded from the primary analysis, while a sensitivity check includes capped barcodes using the minimum integer count consistent with capping.

