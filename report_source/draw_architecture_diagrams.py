from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
F=Path(__file__).resolve().parent/'figures';F.mkdir(exist_ok=True)
COL=['#DFEAF5','#E5DFF1','#DCF0E8','#F8E6D5','#F4DDE4'];INK='#243449'
def canvas(h):
 fig,ax=plt.subplots(figsize=(7.1,h),dpi=240);ax.set(xlim=(0,7.1),ylim=(0,h));ax.axis('off');fig.subplots_adjust(0,0,1,1);return fig,ax
def box(ax,x,y,w,h,t,fs=8.4,c=0):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.025',facecolor=COL[c%5],edgecolor='#748498',linewidth=.8));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,color=INK,linespacing=1.2)
def arrow(ax,a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,linewidth=.85,color='#52657B',connectionstyle='arc3,rad=0'))
def route(ax,pts):
 for a,b in zip(pts[:-2],pts[1:-1]):ax.plot([a[0],b[0]],[a[1],b[1]],color='#52657B',lw=.85)
 arrow(ax,pts[-2],pts[-1])
def save(fig,name):fig.savefig(F/name,facecolor='white');plt.close(fig)
def linear(name,labels,h,note=''):
 fig,ax=canvas(h);gap=.14;w=(7.02-gap*(len(labels)-1))/len(labels);y=.27 if note else .1;hh=h-y-.10
 for i,t in enumerate(labels):
  x=.04+i*(w+gap);box(ax,x,y,w,hh,t,8.1,i)
  if i<len(labels)-1:arrow(ax,(x+w,y+hh/2),(x+w+gap,y+hh/2))
 if note:ax.text(3.55,.065,note,ha='center',va='center',fontsize=7.9,color=INK)
 save(fig,name)
linear('drawing.png',['OHLC through t\n30 trading days','Draw 640 × 640\ntheme / grid\nvolume / MA10','Eight shape rules\nwithin-window\nvalid overlaps kept','ax.transData\npixel boxes\nnormalized labels','YOLO labels\nnext-day target\nstored separately'],1.10)
linear('yolo.png',['RGB chart\nrequested 640','YOLOv8 backbone\nlearned features','Multi-scale neck\nfeature fusion','Detection heads\n3 feature scales','8 classes + boxes\nconfidence + NMS'],1.02,'A/B/C: v8n; Y1: v8s extension. YAML initialization; no pretrained weights; AMP off.')
linear('cnn.png',['RGB chart 640','Resize 224 × 224\nImageNet norm.','ResNet18\ntrain layer4 + head\nfreeze BN statistics','Global pooling\n512 features','Linear 512 → 1\nsigmoid\nP(up t+1)'],1.04,'Set A only for encoder training. The 512 pooled values transfer to Part 2.')
# Compact three-branch diagram, matching the existing main-body footprint.
fig,ax=canvas(1.9);box(ax,1.88,1.47,3.34,.34,'Token IDs → learned 128-d embeddings; max length 96',8.1,0)
branches=[(.05,'RNN: 1 layer; hidden 128\npacked final state → 128',1),(2.43,'BiLSTM: 2 layers; 128/direction\nconcat final forward/backward → 256',2),(4.81,'Transformer: 2 blocks; 4 heads\nd=128; FFN=256; learned positions\npad mask; real-token mean → 128',3)]
for x,t,c in branches:
 box(ax,x,.60,2.24,.64,t,7.8,c);arrow(ax,(3.55,1.47),(x+1.12,1.24));arrow(ax,(x+1.12,.60),(3.55,.43))
box(ax,1.65,.04,3.80,.37,'Dropout 0.3 → linear 3 → sentiment probabilities',8.4,4);save(fig,'text_models.png')
# Parallel branches route in their own gutters. No path intersects the PCA box.
def fusion(name,h):
 fig,ax=canvas(h);scale=h/2.0
 def B(x,y,w,hh,t,fs,c):box(ax,x,y*scale,w,hh*scale,t,fs,c)
 B(.03,1.44,1.93,.44,'Headlines dated t\nassumed known by close',8.0,0)
 B(2.18,1.44,1.93,.44,'Frozen selected BiLSTM\nnegative / neutral / positive',8.0,1)
 B(4.34,1.44,2.05,.44,'Daily mean 3 probabilities\nlog1p(count) + no-news\ntrain-fitted news scale: 5',7.9,2)
 B(.03,.68,1.93,.44,'30-day basket chart\nfixed style through t',8.2,0)
 B(2.18,.68,1.93,.44,'Frozen R4 ResNet18\n512 pooled features',8.2,1)
 B(4.34,.68,2.05,.44,'Train-fitted chart scaling\nPCA 32 → component scaling',8.0,2)
 for y in [1.66,.90]:
  arrow(ax,(1.96,y*scale),(2.18,y*scale));arrow(ax,(4.11,y*scale),(4.34,y*scale))
 # Route news outside the right edge of PCA; chart leaves directly below its box.
 route(ax,[(6.39,1.66*scale),(6.88,1.66*scale),(6.88,.30*scale),(6.33,.30*scale)])
 arrow(ax,(5.36,.68*scale),(5.36,.49*scale))
 B(1.52,.08,4.82,.41,'Concatenate 32 chart + 5 news → L2 logistic → P(up t+1)',8.3,4)
 save(fig,name)
fusion('fusion.png',2.0)
# Larger demo reference: explicit sequence dimensions, settings and selected result.
fig,ax=canvas(3.55)
box(ax,.50,2.92,6.10,.48,'Training-only vocabulary 16,470 | PAD 0 / UNK 1 | padded length 96 | learned embedding 128',9.0,0)
texts=[('Plain RNN\n1 layer; hidden 128\npacked; excludes padding\nfinal real-token state: 128',1),('BiLSTM\n2 bidirectional layers\n128 hidden units / direction\nconcat final states: 256',2),('Transformer encoder\n2 blocks; d_model 128; 4 heads\nFFN 256; learned positions\npad mask + real-token mean: 128',3)]
for i,(t,c) in enumerate(texts):
 x=.05+2.38*i;box(ax,x,1.38,2.23,1.18,t,9.0,c);arrow(ax,(3.55,2.92),(x+1.115,2.56));arrow(ax,(x+1.115,1.38),(3.55,1.12))
box(ax,1.02,.66,5.06,.46,'Dropout 0.3 → linear layer → 3 sentiment logits → softmax',9.4,4)
ax.text(3.55,.34,'Adam lr 0.001 | batch 128 | max 20 epochs | early stop on validation loss: patience 3',ha='center',fontsize=8.8,color=INK)
ax.text(3.55,.12,'Model selection: validation macro-F1. Selected BiLSTM: test accuracy 68.27%; macro-F1 0.6772.',ha='center',fontsize=8.8,color=INK)
save(fig,'text_models_demo.png')
# Higher-detail CNN flow, with training boundary and transferable features.
fig,ax=canvas(2.50)
labels=['RGB 640 × 640\nwhole-image resize\n224 × 224','/255 and ImageNet\nmean / std\nnormalization','ResNet18\nImageNet initialized\nlayer4 trainable','Global average pool\n512-value vector\nexport to Part 2','Linear 512 → 1\nsigmoid → P(up)\nthreshold 0.5']
for i,t in enumerate(labels):
 x=.04+i*1.425;box(ax,x,1.12,1.30,1.05,t,8.6,i)
 if i<4:arrow(ax,(x+1.30,1.645),(x+1.425,1.645))
ax.text(3.55,.78,'Train Set A only: 6,000 charts (2010–2017); validation: 540 charts (2018).',ha='center',fontsize=9.6,color=INK)
ax.text(3.55,.48,'AdamW | head lr 0.001; backbone lr 0.00001 | batch 32 | BCE loss | frozen BN running statistics',ha='center',fontsize=8.9,color=INK)
ax.text(3.55,.18,'Best validation epoch 4 of 10 completed | pooled basket output: 3,745 × 512 float32 values',ha='center',fontsize=9.2,color=INK)
save(fig,'cnn_demo.png')
fusion('fusion_demo.png',3.15)
