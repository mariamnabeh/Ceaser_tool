from pathlib import Path
import subprocess
import cv2
import numpy as np


def generate_lorenz_sequence(
    length,
    initial_state=(1.0, 1.0, 1.0),
    dt=0.01,
    discard=500,
    sigma=10.0,
    rho=28.0,
    beta=8.0 / 3.0,
):
  x = float(initial_state[0])
  y = float(initial_state[1])
  z = float(initial_state[2])
  h2 = 0.5 * dt
  h6 = dt / 6.0

  for _ in range(discard):
    k1x = sigma * (y - x)
    k1y = x * (rho - z) - y
    k1z = x * y - beta * z

    x2 = x + h2 * k1x
    y2 = y + h2 * k1y
    z2 = z + h2 * k1z
    k2x = sigma * (y2 - x2)
    k2y = x2 * (rho - z2) - y2
    k2z = x2 * y2 - beta * z2

    x3 = x + h2 * k2x
    y3 = y + h2 * k2y
    z3 = z + h2 * k2z
    k3x = sigma * (y3 - x3)
    k3y = x3 * (rho - z3) - y3
    k3z = x3 * y3 - beta * z3

    x4 = x + dt * k3x
    y4 = y + dt * k3y
    z4 = z + dt * k3z
    k4x = sigma * (y4 - x4)
    k4y = x4 * (rho - z4) - y4
    k4z = x4 * y4 - beta * z4

    x += h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
    y += h6 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
    z += h6 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)

  seq = np.empty(length, dtype=np.float64)
  for i in range(length):
    k1x = sigma * (y - x)
    k1y = x * (rho - z) - y
    k1z = x * y - beta * z

    x2 = x + h2 * k1x
    y2 = y + h2 * k1y
    z2 = z + h2 * k1z
    k2x = sigma * (y2 - x2)
    k2y = x2 * (rho - z2) - y2
    k2z = x2 * y2 - beta * z2

    x3 = x + h2 * k2x
    y3 = y + h2 * k2y
    z3 = z + h2 * k2z
    k3x = sigma * (y3 - x3)
    k3y = x3 * (rho - z3) - y3
    k3z = x3 * y3 - beta * z3

    x4 = x + dt * k3x
    y4 = y + dt * k3y
    z4 = z + dt * k3z
    k4x = sigma * (y4 - x4)
    k4y = x4 * (rho - z4) - y4
    k4z = x4 * y4 - beta * z4

    x += h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
    y += h6 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
    z += h6 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)

    seq[i] = x + y * 1e-3 + z * 1e-6
  return seq


def lorenz_perm_encrypt(
    img_gray, initial_state=(1.0, 1.0, 1.0), dt=0.01, discard=500
):
  h, w = img_gray.shape
  n = h * w
  seq = generate_lorenz_sequence(
      n, initial_state=initial_state, dt=dt, discard=discard
  )
  perm_idx = np.argsort(seq)

  flat_p = img_gray.flatten()
  permuted_flat = flat_p[perm_idx]
  return permuted_flat.reshape((h, w)).astype(np.uint8), perm_idx


def lorenz_perm_decrypt(cipher_img, perm_idx):
  h, w = cipher_img.shape
  n = h * w
  flat_c = cipher_img.flatten()
  plain_flat = np.empty(n, dtype=np.uint8)
  plain_flat[perm_idx] = flat_c
  return plain_flat.reshape((h, w)).astype(np.uint8)


def compute_entropy(img_gray):
  hist = np.bincount(img_gray.flatten(), minlength=256).astype(np.float64)
  probs = hist[hist > 0] / hist.sum()
  return float(-np.sum(probs * np.log2(probs)))


def compute_correlation(img_gray, num_samples=5000):
  arr = img_gray.astype(np.float64)
  h, w = arr.shape
  rng = np.random.default_rng(42)

  r_h = rng.integers(0, h, size=num_samples)
  c_h = rng.integers(0, w - 1, size=num_samples)
  corr_h = float(np.corrcoef(arr[r_h, c_h], arr[r_h, c_h + 1])[0, 1])

  r_v = rng.integers(0, h - 1, size=num_samples)
  c_v = rng.integers(0, w, size=num_samples)
  corr_v = float(np.corrcoef(arr[r_v, c_v], arr[r_v + 1, c_v])[0, 1])

  r_d = rng.integers(0, h - 1, size=num_samples)
  c_d = rng.integers(0, w - 1, size=num_samples)
  corr_d = float(np.corrcoef(arr[r_d, c_d], arr[r_d + 1, c_d + 1])[0, 1])

  return {"Horizontal": corr_h, "Vertical": corr_v, "Diagonal": corr_d}


def compute_metrics(orig_img, enc_e1, enc_e2):
  p = orig_img.astype(np.float64)
  e1 = enc_e1.astype(np.float64)
  e2 = enc_e2.astype(np.float64)

  mae = float(np.mean(np.abs(p - e1)))
  mse = float(np.mean((p - e1) ** 2))
  psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0**2) / mse))
  npcr = float(np.mean((enc_e1 != enc_e2).astype(np.float64)) * 100.0)
  uaci = float((np.mean(np.abs(e1 - e2)) / 255.0) * 100.0)

  return {
      "MAE": mae,
      "MSE": mse,
      "PSNR (dB)": psnr,
      "NPCR (%)": npcr,
      "UACI (%)": uaci,
  }


def open_in_vscode(files):
  existing = [str(f) for f in files if Path(f).exists()]
  if not existing:
    return
  try:
    subprocess.run(
        ["code", "--reuse-window", *existing],
        check=False,
        shell=True,
    )
  except Exception:
    pass


def solve():
  img_path = Path(
      r"C:\Users\SPARK\Desktop\github\Ceaser_tool\deley_xor\image_512.png"
  )
  out_dir = Path(r"C:\Users\SPARK\Desktop\github\Ceaser_tool\lorenz_perm")
  out_dir.mkdir(parents=True, exist_ok=True)

  img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
  assert img is not None, f"File not found: {img_path}"
  img = cv2.resize(img, (512, 512))

  img_mod = img.copy()
  img_mod[256, 256] = np.uint8((int(img_mod[256, 256]) + 1) % 256)

  key_init = (1.0, 1.0, 1.0)
  e1, perm1 = lorenz_perm_encrypt(img, initial_state=key_init)
  e2, _ = lorenz_perm_encrypt(img_mod, initial_state=key_init)
  dec = lorenz_perm_decrypt(e1, perm1)
  assert np.array_equal(img, dec)

  f1 = out_dir / "cipher_lorenz_perm_e1.png"
  f2 = out_dir / "cipher_lorenz_perm_e2.png"
  f3 = out_dir / "decrypted_lorenz_perm.png"

  assert cv2.imwrite(str(f1), e1), f"Failed to write: {f1}"
  assert cv2.imwrite(str(f2), e2), f"Failed to write: {f2}"
  assert cv2.imwrite(str(f3), dec), f"Failed to write: {f3}"

  open_in_vscode([f1, f3])

  metrics = compute_metrics(img, e1, e2)
  for k, v in metrics.items():
    print(f"{k}: {v:.4f}")

  print(f"Plain Entropy: {compute_entropy(img):.4f}")
  print(f"Cipher Entropy: {compute_entropy(e1):.4f}")

  plain_corr = compute_correlation(img)
  cipher_corr = compute_correlation(e1)
  for axis in ["Horizontal", "Vertical", "Diagonal"]:
    print(f"Plain {axis} Corr: {plain_corr[axis]:.4f}")
    print(f"Cipher {axis} Corr: {cipher_corr[axis]:.4f}")


if __name__ == "__main__":
  solve()