# Negative-marker handling in GSE292219

In GSE292219, per-time deposited feature tables include genes detected in at least three cells, so the negative hepatocyte marker `Des` is absent from the ZT19 feature table while all 18 clock genes are present in every library.

For any absent negative-gate marker, we bound its possible transcript count per cell conservatively as the difference between recorded total transcript depth and the summed lower-bound decoded counts across all measured genes; when a cell's recorded number of detected genes equals its number of positive deposited features, the absent marker count is strictly zero. Cells passing the hepatocyte marker gate under this conservative bound form the primary enriched population, complemented by a sensitivity analysis restricting the marker gate to the 13 markers shared across all six libraries and an all-cell sensitivity analysis across all depth-eligible uncapped barcodes.

