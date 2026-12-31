from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
import sys
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
import vizlib
df=pd.read_csv(HERE/"data"/"scatter_dense.csv")
vizlib.style_defaults()

fig,axs=plt.subplots(2,2,figsize=(10,8))
axs[0,0].scatter(df.x,df.y,s=8,color=vizlib.PALETTE["series"][0])
axs[0,0].set_title("Opaque")
axs[0,1].scatter(df.x,df.y,s=8,alpha=.08,color=vizlib.PALETTE["series"][0])
axs[0,1].set_title("Transparent: alpha=0.08")
axs[1,0].hexbin(df.x,df.y,gridsize=55,cmap="Blues",mincnt=1)
axs[1,0].set_title("Hexbin: gridsize=55")

kde=gaussian_kde(df[["x","y"]].to_numpy().T)
x=np.linspace(df.x.min(),df.x.max(),200)
y=np.linspace(df.y.min(),df.y.max(),200)
xx,yy=np.meshgrid(x,y)
zz=kde(np.vstack([xx.ravel(),yy.ravel()])).reshape(xx.shape)
axs[1,1].contourf(xx,yy,zz,cmap="Blues")
axs[1,1].set_title("2-D KDE")

for ax in axs.flat:
    ax.scatter(3.1,3.0,s=100,facecolors="none",edgecolors="red",lw=2)
    ax.set_xlabel("x"); ax.set_ylabel("y")

OUT=HERE/"outputs"/"Part_B"
OUT.mkdir(parents=True,exist_ok=True)
vizlib.save_fig(fig,OUT/"B2_overplotting.png",
                note="Source: synthetic scatter_dense.csv (n=9,000); red ring marks (3.1, 3.0).")
print("Opaque: cluster obscured.")
print("Transparent: visible, alpha=0.08.")
print("Hexbin: visible, gridsize=55.")
print("2-D KDE: visible.")
