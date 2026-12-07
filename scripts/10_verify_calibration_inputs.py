from pathlib import Path
import numpy as np

root = Path("outputs/bootstrap")

error = np.load(root / "pixel_reconstruction_error.npy")
std = np.load(root / "pixel_standard_deviation.npy")

print("ERROR ARRAY")
print("Shape:", error.shape)
print("Data type:", error.dtype)
print("Minimum:", error.min())
print("Maximum:", error.max())
print("Mean:", error.mean())
print("Finite:", np.isfinite(error).all())

print("\nSTANDARD DEVIATION ARRAY")
print("Shape:", std.shape)
print("Data type:", std.dtype)
print("Minimum:", std.min())
print("Maximum:", std.max())
print("Finite:", np.isfinite(std).all())

if std.ndim == 3:
    variability = np.sqrt(np.mean(std.astype(np.float64)**2, axis=2))
else:
    variability = std

print("\nAGGREGATED VARIABILITY")
print("Shape:", variability.shape)
print("Mean:", variability.mean())
print("Median:", np.median(variability))
print("95th percentile:", np.percentile(variability, 95))

if error.shape == variability.shape:
    print("Correlation:", np.corrcoef(
        error.ravel(),
        variability.ravel()
    )[0, 1])

print("\nInput verification completed.")
