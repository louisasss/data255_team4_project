import sys
import pandas as pd
import matplotlib.pyplot as plt

fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))
for run_id in sys.argv[1:]:
    df = pd.read_csv(f"results/curves/{run_id}.csv")
    line, = ax_loss.plot(df.epoch, df.train_loss, "--", label=f"{run_id} train")
    ax_loss.plot(df.epoch, df.val_loss, "-", color=line.get_color(), label=f"{run_id} val")
    ax_acc.plot(df.epoch, df.train_acc, "--", color=line.get_color())
    ax_acc.plot(df.epoch, df.val_acc, "-", color=line.get_color())

ax_loss.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Loss")
ax_acc.set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy")
ax_loss.legend(fontsize=8)
fig.tight_layout()
fig.savefig("results/figures/curves_b250_s1.png", dpi=200)
print("saved results/figures/curves_b250_s1.png")