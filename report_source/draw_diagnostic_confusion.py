from pathlib import Path
SRC=Path(__file__).resolve().parent
FIG=SRC/'figures'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd,numpy as np
cm=pd.read_csv(SRC/'supporting_results/part1/YOLO_Y1/diagnostic_confusion_matrix_conf025.csv',index_col=0)
fig,ax=plt.subplots(figsize=(10.2,8.8),dpi=190)
colors=LinearSegmentedColormap.from_list('pastel_matrix',['#FCFAFD','#ECE5F2','#C8C2DF','#A4AFCC'])
im=ax.imshow(cm.to_numpy(),cmap=colors,vmin=0,vmax=cm.to_numpy().max());names=[x.replace(' ','\n') if len(x)>10 else x for x in cm.columns]
ax.set(xticks=range(9),yticks=range(9),xticklabels=names,yticklabels=names,xlabel='True class',ylabel='Predicted class')
ax.tick_params(axis='x',labelsize=8.5);ax.tick_params(axis='y',labelsize=8.5)
for i in range(9):
 for j in range(9):ax.text(j,i,str(int(cm.iloc[i,j])),ha='center',va='center',fontsize=9,color='#243449')
ax.set_title('Y1 fixed diagnostic operating point\nConfidence ≥0.25 | matching IoU ≥0.50 | same-class matches first',fontsize=12,pad=12)
fig.colorbar(im,ax=ax,fraction=.044,pad=.03,label='Box assignments')
fig.text(.5,.02,'540 images | 4,399 true boxes | 4,880 retained predictions | background column: 842',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.035,1,1]);fig.savefig(FIG/'yolo_confusion.png');plt.close(fig)
