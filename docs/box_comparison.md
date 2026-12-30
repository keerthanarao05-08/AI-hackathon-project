# Orthopedics reference comparison

Run the bone detector in Medical Image Lab. Predicted boxes are numbered and
show the model's scores. The displayed score threshold is 0.25, applied after
the detector's internal filtering. The internal score floor is shown in the
app as well. Scores do not establish a clinical probability or diagnosis.

The optional comparison accepts a JSON file prepared from separate reference
annotations. The app does not generate or verify ground-truth labels. Use only
appropriately reviewed annotations for the exact uploaded image.

## JSON fields

The root object must contain these fields.

| Field | Required value |
|---|---|
| `coordinate_format` | `"xyxy_pixels"` |
| `image_sha256` | SHA-256 of the exact uploaded image bytes |
| `width`, `height` | Uploaded image dimensions in pixels |
| `boxes` | List of reference objects |

Each reference object contains `label` with the value `"Fracture"` and
`box` with four pixel coordinates in the order `[x_min, y_min, x_max, y_max]`.
Coordinates start at the top-left and must fall within the image. The Lab
shows the hash and dimensions after analysis. On Windows, the original image
hash can also be obtained with `Get-FileHash -Algorithm SHA256 -LiteralPath
"path-to-image.png"`. Use its lowercase hex value in the JSON.

Do not create labels to make the demo look successful. An empty list means
the supplied annotation explicitly contains no fracture boxes. It is not
equivalent to an unannotated image. Convert any normalized or other annotation
coordinates to pixel coordinates using the original image dimensions first.

## Interpretation

Green boxes are model predictions. Orange boxes in the separate reference
preview come from the uploaded annotation. IoU is intersection area divided by
union area. The table reports the best same-label reference for each prediction
and whether the intersection is nonzero. Multiple predictions can match the
same reference. With no reference boxes, IoU is undefined and overlap is false.

This is a visual comparison for one image. It does not measure clinical
accuracy, sensitivity or mAP. Those require an independent, appropriately
annotated dataset and a defined matching protocol. Neither an overlapping box
nor an empty prediction confirms or excludes a fracture.
