"""Vector QR code for the live demo, placed next to the links block of the paper.

Usage: pip install qrcode && python paper/make_qr.py  -> paper/figs/qr_demo.pdf
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import qrcode  # noqa: E402

URL = "https://cfr-poker.vercel.app"
OUT = Path(__file__).resolve().parent / "figs" / "qr_demo.pdf"

qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=0)
qr.add_data(URL)
qr.make(fit=True)
m = qr.get_matrix()
n = len(m)
fig = plt.figure(figsize=(1, 1))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, n); ax.set_ylim(n, 0); ax.set_aspect("equal"); ax.axis("off")
for y, row in enumerate(m):
    for x, on in enumerate(row):
        if on:
            ax.add_patch(plt.Rectangle((x, y), 1, 1, color="black", lw=0))
fig.savefig(OUT)
print(f"wrote {OUT} ({n}x{n} modules)")
