"""Domain-adaptation fine-tune for the existing Oracle hybrid checkpoint.

Nothing here rebuilds the architecture. The pipeline materialises a mixed
real/synthetic image library, builds group- and generator-disjoint splits,
fine-tunes the saved ``OracleHybridDetector`` weights with FF++ replay, then
recalibrates the decision threshold on the mixed validation set and reports
each evaluation bucket separately.
"""

from __future__ import annotations

BUCKETS = (
    "ffpp",
    "synthetic_portrait",
    "synthetic_art",
    "real_photo",
    "real_art",
    "edited_photoshop",
)

# The four buckets the research protocol reports separately. Real photographs
# and real artwork stay distinguishable in the manifest but are also reported
# together as the "real" side of the problem.
REPORT_BUCKETS = {
    "1_ffpp": ("ffpp",),
    "2_synthetic_portraits": ("synthetic_portrait",),
    "3_synthetic_artwork": ("synthetic_art",),
    "4_real_photo_and_art": ("real_photo", "real_art"),
    "5_photoshop_edits": ("edited_photoshop",),
}

REAL_BUCKETS = ("real_photo", "real_art")
