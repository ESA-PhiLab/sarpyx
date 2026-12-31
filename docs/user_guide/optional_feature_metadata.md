# Optional feature declarations across TOPS swaths

A shared optional feature array spans many source sequences and subswaths.
Its global attributes therefore describe the estimator, not one source swath.

Native subaperture feature metadata such as `subap_group=IW2_VH` is canonicalized
to `subap_group=VH` at shared-array registration. The actual subswath remains
available in each sequence's `swath` coordinate. Native tile metadata is not
modified. Existing incompatible shared declarations fail; publication does not
migrate old datasets.

Only the recognized `IW1_`, `IW2_`, and `IW3_` prefixes on polarization groups
are normalized. Different polarizations, window sizes, estimators, other
scientific attributes, and dtypes still conflict and fail.
